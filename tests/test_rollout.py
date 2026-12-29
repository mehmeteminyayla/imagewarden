from contextlib import contextmanager
from threading import Event

import httpx
import pytest
from support import start_with_baseline

from imagewarden.alerts import Alerts
from imagewarden.backends import FakeBackend
from imagewarden.config import Release, Settings
from imagewarden.engine import Engine, JobError
from imagewarden.registry import InvalidTransition, Registry
from imagewarden.safety import FakeClassifier


class Clock:
    now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Scorer:
    def score(self, prompt, image):
        return 0.5


@contextmanager
def service(tmp_path, *, probation=0, alerts=None, revision="a" * 40):
    settings = Settings(
        api_key="test-client",
        admin_key="test-admin",
        queue_size=32,
        min_probation_s=probation,
        nsfw_threshold=0.5,
    )
    clock = Clock()
    registry = Registry(tmp_path / "db", clock=clock)
    base = Release(
        id="base",
        repo="test/model",
        revision="a" * 40,
        dtype="bfloat16",
        steps=4,
        guidance_scale=1,
        width=32,
        height=32,
    )
    registry.register(base)
    registry.register(base.model_copy(update={"id": "trial", "revision": revision}))
    registry.bootstrap("base")
    backend = FakeBackend(
        clock=clock, wait=clock.advance, delay={"base": 0.01, "trial": 0.01}
    )
    golden = [
        {
            "id": f"g{i:03d}",
            "seed": i,
            "prompt": f"vase {i}",
            "split": "gate" if i < 20 else "probe",
        }
        for i in range(60)
    ]
    engine = Engine(
        settings,
        registry,
        backend,
        FakeClassifier(),
        Scorer(),
        golden,
        alerts,
        clock=clock,
        calibration={
            "env_key": "fake",
            "stable_digest": base.digest,
            "margins": {"alignment": 0.01, "detail": 0.1},
        },
    )
    try:
        start_with_baseline(engine)
        yield engine
    finally:
        engine.stop()


def assert_outcome(engine, state, reason):
    assert engine.wait_for_idle(timeout=5)
    assert engine.registry.states() == {"base": "stable", "trial": state}
    assert any(
        event["kind"] == state
        and event["reason"] == reason
        and event["release_id"] == "trial"
        for event in engine.registry.events()
    )
    assert engine.submit("live", 1).result(5).release_id == "base"


@contextmanager
def pause_probe(engine, monkeypatch, seed):
    entered, resume = Event(), Event()
    generate = engine.backend.generate

    def hold(release, prompt, current_seed, deadline):
        if release.id == "trial" and prompt == f"vase {seed}":
            entered.set()
            assert resume.wait(5)
        return generate(release, prompt, current_seed, deadline)

    monkeypatch.setattr(engine.backend, "generate", hold)
    try:
        yield entered
    finally:
        resume.set()


def test_blurred_candidate_rejected_before_live_traffic(tmp_path, monkeypatch):
    with service(tmp_path) as engine:
        engine.backend.blur["trial"] = 1.5
        with pause_probe(engine, monkeypatch, 0) as entered:
            engine.promote("trial", skip_gate=False)
            assert entered.wait(5)
            assert engine.registry.serving().id == "base"
            live = engine.submit("live", 0)
        assert live.result(5).release_id == "base"
        assert_outcome(engine, "rejected", "quality")


@pytest.mark.parametrize("reason", ["quality", "latency", "errors"])
def test_automatic_rollback(tmp_path, reason):
    with service(tmp_path) as engine:
        if reason == "quality":
            engine.backend.blur["trial"] = 1.5
        elif reason == "latency":
            engine.backend.delay["trial"] = 0.03
        else:
            engine.backend.failure.add("trial")
        engine.promote("trial", skip_gate=True)
        assert_outcome(engine, "rolled_back", reason)


def test_healthy_release_needs_all_scores_and_full_duration(tmp_path, monkeypatch):
    with service(tmp_path, probation=600) as engine:
        with pause_probe(engine, monkeypatch, 59) as entered:
            engine.promote("trial", skip_gate=False)
            assert entered.wait(5)
            assert engine.registry.states()["trial"] == "probation"
            assert len(engine.registry.scores("trial", "fake")) == 59
        assert engine.submit("live", 10).result(5).release_id == "trial"
        assert len(engine.registry.scores("trial", "fake")) == 60
        assert engine.registry.stable().id == "base"
        engine.clock.advance(600)
        engine.submit("live", 11).result(5)
        assert engine.wait_for_idle(timeout=5)
        assert engine.registry.states() == {"base": "retired", "trial": "stable"}
        # The margins still belong to the old stable release.
        engine.registry.register(
            engine.registry.stable().model_copy(update={"id": "next"})
        )
        with pytest.raises(InvalidTransition, match="[Cc]alibrat"):
            engine.promote("next", skip_gate=False)


def test_waiting_requests_survive_rollback(tmp_path, monkeypatch):
    with service(tmp_path) as engine:
        engine.backend.blur["trial"] = 1.5
        with pause_probe(engine, monkeypatch, 19) as entered:
            engine.promote("trial", skip_gate=True)
            assert entered.wait(5)
            assert engine.registry.serving().id == "trial"
            waiting = [engine.submit("live", i) for i in range(5)]
        assert [f.result(5).release_id for f in waiting] == ["base"] * 5
        assert_outcome(engine, "rolled_back", "quality")


def test_candidate_load_oom_keeps_stable_available(tmp_path, monkeypatch):
    with service(tmp_path, revision="b" * 40) as engine:

        def prepare(release):
            if release.id == "trial":
                raise MemoryError("out of memory")

        monkeypatch.setattr(engine.backend, "prepare", prepare)
        engine.promote("trial", skip_gate=False)
        assert engine.wait_for_idle(timeout=5)
        assert engine.registry.states()["trial"] == "rejected"
        assert engine.submit("live", 0).result(5).release_id == "base"


def test_webhook_exception_cannot_prevent_rollback(tmp_path, monkeypatch):
    sent = Event()

    def fail(*args, **kwargs):
        sent.set()
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "post", fail)
    with service(
        tmp_path, alerts=Alerts(webhook_url="https://example.invalid/hook")
    ) as engine:
        engine.backend.failure.add("trial")
        engine.promote("trial", skip_gate=True)
        assert_outcome(engine, "rolled_back", "errors")
        assert sent.wait(5)


def test_long_queue_time_alone_does_not_roll_back(tmp_path, monkeypatch):
    with service(tmp_path) as engine:
        generated = []
        generate = engine.backend.generate

        def trace(release, prompt, seed, deadline):
            generated.append(prompt)
            return generate(release, prompt, seed, deadline)

        monkeypatch.setattr(engine.backend, "generate", trace)
        with pause_probe(engine, monkeypatch, 0) as entered:
            engine.promote("trial", skip_gate=True)
            assert entered.wait(5)
            waiting = [engine.submit("live", i) for i in range(25)]
        results = [f.result(5) for f in waiting]
        assert generated[:7] == ["vase 0", *(["live"] * 5), "vase 1"]
        assert all(r.release_id == "trial" for r in results)
        assert results[-1].timings_ms["queue"] > 10 * results[-1].timings_ms["generate"]
        assert engine.wait_for_idle(timeout=5)
        assert engine.registry.stable().id == "trial"


def test_different_weights_gate_finishes_before_serving_waiting_request(
    tmp_path, monkeypatch
):
    with service(tmp_path, probation=600, revision="b" * 40) as engine:
        with pause_probe(engine, monkeypatch, 0) as entered:
            engine.promote("trial", skip_gate=False)
            assert entered.wait(5)
            waiting = engine.submit("live", 0)
        assert waiting.result(5).release_id == "trial"
        assert engine.registry.states()["trial"] == "probation"


@pytest.mark.parametrize(
    ("fail", "code", "kind"),
    [
        (False, "output_blocked", "live_block_rate"),
        (True, "safety_unavailable", "safety_unavailable"),
    ],
)
def test_live_safety_alerts_never_roll_back(tmp_path, monkeypatch, fail, code, kind):
    with service(tmp_path, probation=600) as engine:
        with pause_probe(engine, monkeypatch, 59) as entered:
            engine.promote("trial", skip_gate=True)
            assert entered.wait(5)
        engine.submit("live", 0).result(5)
        engine.classifier.fail = fail
        engine.classifier.probability = 1.0
        for seed in range(20):
            with pytest.raises(JobError, match=code):
                engine.submit("live", seed).result(5)
        assert engine.registry.states()["trial"] == "probation"
        assert any(e["kind"] == kind for e in engine.registry.events())


def test_different_weights_gate_interruption_is_measured(tmp_path):
    with service(tmp_path, revision="b" * 40) as engine:
        engine.backend.blur["trial"] = 1.5
        engine.promote("trial", skip_gate=False)
        assert_outcome(engine, "rejected", "quality")
        interruption = next(
            e for e in engine.registry.events() if e["kind"] == "gate_interruption"
        )
        assert interruption["details"]["seconds"] == pytest.approx(0.2)


def test_same_weights_gate_interleaves_live_requests(tmp_path, monkeypatch):
    with service(tmp_path) as engine:
        observed = []
        generate = engine.backend.generate

        def record(release, prompt, seed, deadline):
            observed.append((release.id, prompt))
            return generate(release, prompt, seed, deadline)

        monkeypatch.setattr(engine.backend, "generate", record)
        with pause_probe(engine, monkeypatch, 0) as entered:
            engine.promote("trial", skip_gate=False)
            assert entered.wait(5)
            waiting = [engine.submit("live", x) for x in range(3)]
        assert all(f.result(5).release_id == "base" for f in waiting)
        assert observed[:4] == [
            ("trial", "vase 0"),
            ("base", "live"),
            ("trial", "vase 1"),
            ("base", "live"),
        ]


def test_unavailable_classifier_cannot_strand_requests_during_batch_gate(
    tmp_path, monkeypatch
):
    with service(tmp_path, revision="b" * 40) as engine:
        engine.classifier.fail = True
        with pause_probe(engine, monkeypatch, 0) as entered:
            engine.promote("trial", skip_gate=False)
            assert entered.wait(5)
            waiting = engine.submit("live", 1)
        with pytest.raises(JobError, match="safety_unavailable"):
            waiting.result(1)
        assert engine.registry.states()["trial"] == "gating"
        assert engine.rollback() == "trial"


def test_stop_with_active_trial_releases_idle_waiters(tmp_path, monkeypatch):
    with service(tmp_path, probation=600) as engine:
        with pause_probe(engine, monkeypatch, 59) as entered:
            engine.promote("trial", skip_gate=True)
            assert entered.wait(5)
        engine.stop()
        with pytest.raises(RuntimeError, match="stopped"):
            engine.wait_for_idle(timeout=0)


def test_download_finishes_before_the_candidate_takes_the_worker(tmp_path, monkeypatch):
    with service(tmp_path, revision="b" * 40) as engine:
        trial = engine.registry.stable().model_copy(
            update={"id": "trial", "revision": "b" * 40}
        )

        def download(release):
            assert release == trial
            assert engine.registry.states()["trial"] == "registered"
            assert engine.submit("live", 1).result(5).release_id == "base"

        monkeypatch.setattr(engine.backend, "fetch", download)
        engine.fetch(trial)

        def offline(release):
            raise OSError("offline")

        monkeypatch.setattr(engine.backend, "fetch", offline)
        with pytest.raises(InvalidTransition, match="download"):
            engine.fetch(trial)
        assert engine.registry.states()["trial"] == "registered"
