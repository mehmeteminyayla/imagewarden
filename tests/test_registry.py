import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier

import pytest

from imagewarden.config import Release
from imagewarden.registry import GoldenScore, InvalidTransition, Registry

BASE = Release(
    id="base",
    repo="test/model",
    revision="a" * 40,
    dtype="bfloat16",
    steps=4,
    guidance_scale=1.0,
    width=1024,
    height=1024,
)
TRIAL = BASE.model_copy(update={"id": "trial", "steps": 1})


@pytest.fixture
def path(tmp_path):
    return tmp_path / "registry.db"


@pytest.fixture
def registry(path):
    registry = Registry(path, clock=lambda: 42.0)
    registry.register(BASE)
    registry.register(TRIAL)
    registry.bootstrap(BASE.id)
    return registry


@pytest.fixture
def db(registry, path):
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        yield connection


def test_before_bootstrap(path):
    registry = Registry(path)
    assert registry.stable() is registry.candidate() is None
    with pytest.raises(InvalidTransition):
        registry.serving()
    with pytest.raises(InvalidTransition):
        registry.bootstrap("unknown")
    registry.register(BASE)
    for skip_gate in (False, True):
        with pytest.raises(InvalidTransition):
            registry.begin(BASE.id, skip_gate=skip_gate)
    registry.bootstrap(BASE.id)
    assert registry.serving() == registry.stable() == BASE


def test_registration_is_immutable_and_idempotent(registry, db):
    registry.register(BASE)
    with pytest.raises(ValueError):
        registry.register(BASE.model_copy(update={"steps": 8}))
    assert registry.stable() == BASE
    assert db.execute(
        "SELECT digest, created_at FROM releases WHERE id='base'"
    ).fetchone() == (BASE.digest, 42.0)
    assert db.execute(
        "SELECT count(*) FROM events WHERE release_id='base'"
    ).fetchone() == (2,)


@pytest.mark.parametrize("skip_gate", [False, True])
def test_promotion_and_repromotion_of_retired_release(registry, db, skip_gate):
    for old, new in [(BASE, TRIAL), (TRIAL, BASE)]:
        registry.begin(new.id, skip_gate=skip_gate)
        assert registry.candidate() == new
        if not skip_gate:
            assert registry.serving() == old
            registry.to_probation(new.id)
        assert registry.stable() == old
        assert registry.serving() == new
        registry.finalize()
        assert registry.stable() == registry.serving() == new
        assert registry.candidate() is None
        assert db.execute(
            "SELECT status FROM releases WHERE id=?", (old.id,)
        ).fetchone() == ("retired",)


@pytest.mark.parametrize(
    "state",
    [
        "unknown",
        "registered",
        "stable",
        "retired",
        "gating",
        "probation",
        "rejected",
        "rolled_back",
    ],
)
def test_invalid_transitions_leave_registry_unchanged(registry, db, state):
    if state in {"gating", "rejected"}:
        registry.begin(TRIAL.id, skip_gate=False)
        if state == "rejected":
            registry.reject(TRIAL.id, "quality", {})
    if state in {"probation", "rolled_back", "retired"}:
        registry.begin(TRIAL.id, skip_gate=True)
        if state == "rolled_back":
            registry.rollback("manual", {})
        if state == "retired":
            registry.finalize()
    target = {"unknown": "missing", "stable": BASE.id, "retired": BASE.id}.get(
        state, TRIAL.id
    )
    before = list(db.iterdump())
    with pytest.raises(InvalidTransition):
        registry.bootstrap(target)
    if state not in {"registered", "retired"}:
        for skip_gate in (False, True):
            with pytest.raises(InvalidTransition):
                registry.begin(target, skip_gate=skip_gate)
    if state != "gating":
        with pytest.raises(InvalidTransition):
            registry.to_probation(target)
        with pytest.raises(InvalidTransition):
            registry.reject(target, "manual", {})
    if state != "probation":
        with pytest.raises(InvalidTransition):
            registry.finalize()
    if state == "gating":
        with pytest.raises(InvalidTransition):
            registry.rollback("manual", {})
    assert list(db.iterdump()) == before


@pytest.mark.parametrize("skip_gate", [False, True])
def test_reject_or_rollback_preserves_stable_and_records_reason(
    registry, db, skip_gate
):
    stable = "SELECT * FROM releases WHERE status='stable'"
    before = db.execute(stable).fetchone()
    registry.begin(TRIAL.id, skip_gate=skip_gate)
    details = {"metric": "detail"}
    if skip_gate:
        assert registry.rollback("quality", details) == TRIAL.id
        kind = "rolled_back"
    else:
        registry.reject(TRIAL.id, "quality", details)
        kind = "rejected"
    assert registry.rollback("manual", {}) is None
    assert registry.candidate() is None
    assert registry.serving() == BASE
    assert db.execute(stable).fetchone() == before
    assert db.execute("SELECT status FROM releases WHERE id='trial'").fetchone() == (
        kind,
    )
    event = db.execute(
        "SELECT ts, release_id, kind, reason, details_json FROM events ORDER BY id DESC"
    ).fetchone()
    assert event[:4] == (42.0, TRIAL.id, kind, "quality")
    assert json.loads(event[4]) == details


@pytest.mark.parametrize("skip_gate", [False, True])
def test_recovery_handles_gate_and_probation_once(registry, db, path, skip_gate):
    registry.begin(TRIAL.id, skip_gate=skip_gate)
    reopened = Registry(path)
    assert reopened.candidate() == TRIAL
    assert reopened.recover_on_start() == TRIAL.id
    assert reopened.recover_on_start() is None
    assert reopened.serving() == BASE
    assert reopened.candidate() is None
    assert db.execute(
        "SELECT kind, reason FROM events WHERE release_id='trial' ORDER BY id DESC"
    ).fetchone() == ("rolled_back", "restart")
    with pytest.raises(InvalidTransition):
        reopened.begin(TRIAL.id, skip_gate=False)


def test_simultaneous_promotions_have_one_winner(registry, path):
    other = BASE.model_copy(update={"id": "other"})
    registry.register(other)
    barrier = Barrier(2, timeout=5)

    def promote(client, release, skip_gate):
        barrier.wait()
        try:
            client.begin(release.id, skip_gate=skip_gate)
        except InvalidTransition:
            return None
        return release

    with ThreadPoolExecutor(max_workers=2) as pool:
        gated = pool.submit(promote, registry, TRIAL, False)
        direct = pool.submit(promote, Registry(path), other, True)
    assert (gated.result(), direct.result()) in [(TRIAL, None), (None, other)]
    assert registry.candidate() == (gated.result() or direct.result())


def test_database_enforces_unique_stable_and_candidate(registry, db):
    assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    registry.register(BASE.model_copy(update={"id": "other"}))
    registry.begin(TRIAL.id, skip_gate=False)
    for status in ("stable", "gating", "probation"):
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE releases SET status=? WHERE id='other'", (status,))


@pytest.mark.parametrize("operation", ["rollback", "finalize"])
def test_event_failure_aborts_whole_transition(registry, db, operation):
    registry.begin(TRIAL.id, skip_gate=True)
    db.execute("""
        CREATE TRIGGER fail_event BEFORE INSERT ON events WHEN NEW.release_id='trial'
        BEGIN SELECT RAISE(ABORT, 'event failed'); END
    """)
    before = list(db.iterdump())
    with pytest.raises(sqlite3.IntegrityError, match="event failed"):
        if operation == "rollback":
            registry.rollback("manual", {})
        else:
            registry.finalize()
    assert list(db.iterdump()) == before


def test_scores_are_persistent_and_scoped_by_release_environment_and_prompt(
    registry, path
):
    first = GoldenScore("g001", 0.2, 3.0, 80.0, False)
    second = replace(first, prompt_id="g002")
    updated = replace(first, blocked=True, alignment=0.3, detail=2.0, generate_ms=95)
    registry.save_score(BASE.id, "gpu-a", first)
    registry.save_score(BASE.id, "gpu-a", second)
    registry.save_score(BASE.id, "gpu-b", first)
    registry.save_score(TRIAL.id, "gpu-a", first)
    registry.save_score(BASE.id, "gpu-a", updated)
    reopened = Registry(path)
    scores = reopened.scores(BASE.id, "gpu-a")
    assert scores == {"g001": updated, "g002": second}
    assert scores["g001"].blocked is True
    assert reopened.scores(BASE.id, "gpu-b") == {"g001": first}
    assert reopened.scores(TRIAL.id, "gpu-a") == {"g001": first}
    assert reopened.scores(TRIAL.id, "gpu-b") == {}
    with pytest.raises(sqlite3.IntegrityError):
        registry.save_score("missing", "gpu-a", first)
