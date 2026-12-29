"""Transactional release state, event history and golden-set measurements."""

import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from .config import Release

_SCHEMA = """
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS releases (
    id TEXT PRIMARY KEY NOT NULL,
    spec_json TEXT NOT NULL,
    digest TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN (
        'registered', 'gating', 'probation', 'stable', 'retired', 'rejected', 'rolled_back'
    )),
    created_at REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS one_stable ON releases(status)
    WHERE status = 'stable';
CREATE UNIQUE INDEX IF NOT EXISTS one_candidate ON releases(1)
    WHERE status IN ('gating', 'probation');
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    release_id TEXT NOT NULL REFERENCES releases(id),
    kind TEXT NOT NULL,
    reason TEXT,
    details_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scores (
    release_id TEXT NOT NULL REFERENCES releases(id),
    prompt_id TEXT NOT NULL,
    env_key TEXT NOT NULL,
    alignment REAL NOT NULL,
    detail REAL NOT NULL,
    generate_ms REAL NOT NULL,
    blocked INTEGER NOT NULL CHECK (blocked IN (0, 1)),
    PRIMARY KEY (release_id, env_key, prompt_id)
);
"""


class InvalidTransition(ValueError):
    """The current registry state does not allow the requested change."""


@dataclass(frozen=True)
class GoldenScore:
    prompt_id: str
    alignment: float
    detail: float
    generate_ms: float
    blocked: bool


class Registry:
    def __init__(self, db_path: Path, clock: Callable[[], float] = time.time):
        self._path = db_path
        self._clock = clock
        with self._connect() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            if write:
                # Reserve the writer before checking any transition preconditions.
                db.execute("BEGIN IMMEDIATE")
            yield db

    def _event(
        self,
        db: sqlite3.Connection,
        release_id: str,
        kind: str,
        reason: str | None = None,
        details: dict | None = None,
    ) -> None:
        db.execute(
            "INSERT INTO events (ts, release_id, kind, reason, details_json) VALUES (?, ?, ?, ?, ?)",
            (
                self._clock(),
                release_id,
                kind,
                reason,
                json.dumps(details or {}, allow_nan=False),
            ),
        )

    def register(self, release: Release) -> None:
        with self._connect(write=True) as db:
            row = db.execute(
                "SELECT digest FROM releases WHERE id=?", (release.id,)
            ).fetchone()
            if row:
                if row[0] != release.digest:
                    raise InvalidTransition(
                        f"Release {release.id!r} has different content"
                    )
                return
            db.execute(
                """INSERT INTO releases (id, spec_json, digest, status, created_at)
                   VALUES (?, ?, ?, 'registered', ?)""",
                (release.id, release.model_dump_json(), release.digest, self._clock()),
            )
            self._event(db, release.id, "registered")

    def _transition(
        self,
        db: sqlite3.Connection,
        release_id: str,
        allowed: tuple[str, ...],
        status: str,
        reason: str | None = None,
        details: dict | None = None,
    ) -> None:
        row = db.execute(
            "SELECT status FROM releases WHERE id=?", (release_id,)
        ).fetchone()
        if not row or row[0] not in allowed:
            current = row[0] if row else "unknown"
            raise InvalidTransition(f"Release {release_id!r}: {current} -> {status}")
        db.execute("UPDATE releases SET status=? WHERE id=?", (status, release_id))
        self._event(db, release_id, status, reason, details)

    @staticmethod
    def _stable_id(db: sqlite3.Connection) -> str | None:
        row = db.execute("SELECT id FROM releases WHERE status='stable'").fetchone()
        return row[0] if row else None

    @staticmethod
    def _candidate_id(db: sqlite3.Connection) -> str | None:
        row = db.execute(
            "SELECT id FROM releases WHERE status IN ('gating', 'probation')"
        ).fetchone()
        return row[0] if row else None

    def bootstrap(self, release_id: str) -> None:
        with self._connect(write=True) as db:
            if self._stable_id(db) is not None:
                raise InvalidTransition("Stable release already exists")
            self._transition(db, release_id, ("registered",), "stable", "bootstrap")

    def begin(self, release_id: str, *, skip_gate: bool) -> None:
        with self._connect(write=True) as db:
            if self._stable_id(db) is None:
                raise InvalidTransition("Bootstrap a stable release first")
            if self._candidate_id(db) is not None:
                raise InvalidTransition("Candidate already exists")
            status = "probation" if skip_gate else "gating"
            self._transition(db, release_id, ("registered", "retired"), status)

    def to_probation(self, release_id: str) -> None:
        with self._connect(write=True) as db:
            self._transition(db, release_id, ("gating",), "probation")

    def reject(self, release_id: str, reason: str, details: dict) -> None:
        with self._connect(write=True) as db:
            self._transition(db, release_id, ("gating",), "rejected", reason, details)

    def rollback(self, reason: str, details: dict) -> str | None:
        with self._connect(write=True) as db:
            candidate = self._candidate_id(db)
            if candidate is None:
                return None
            allowed = ("gating", "probation") if reason == "restart" else ("probation",)
            self._transition(db, candidate, allowed, "rolled_back", reason, details)
            return candidate

    def recover_on_start(self) -> str | None:
        return self.rollback("restart", {})

    def finalize(self) -> None:
        with self._connect(write=True) as db:
            stable = self._stable_id(db)
            candidate = self._candidate_id(db)
            if stable is None or candidate is None:
                raise InvalidTransition(
                    "Finalization requires a stable release and a candidate"
                )
            self._transition(db, stable, ("stable",), "retired")
            self._transition(db, candidate, ("probation",), "stable")

    def _release(self, preferred: str, fallback: str | None = None) -> Release | None:
        with self._connect() as db:
            row = db.execute(
                """SELECT spec_json FROM releases WHERE status IN (?, ?)
                   ORDER BY status = ? DESC LIMIT 1""",
                (preferred, fallback, preferred),
            ).fetchone()
        return Release.model_validate_json(row[0]) if row else None

    def serving(self) -> Release:
        release = self._release("probation", "stable")
        if release is None:
            raise InvalidTransition("No serving release")
        return release

    def stable(self) -> Release | None:
        return self._release("stable")

    def candidate(self) -> Release | None:
        return self._release("gating", "probation")

    def save_score(self, release_id: str, env_key: str, score: GoldenScore) -> None:
        with self._connect(write=True) as db:
            db.execute(
                """INSERT INTO scores
                       (release_id, prompt_id, env_key, alignment, detail, generate_ms, blocked)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (release_id, env_key, prompt_id) DO UPDATE SET
                       alignment=excluded.alignment, detail=excluded.detail,
                       generate_ms=excluded.generate_ms, blocked=excluded.blocked""",
                (
                    release_id,
                    score.prompt_id,
                    env_key,
                    score.alignment,
                    score.detail,
                    score.generate_ms,
                    score.blocked,
                ),
            )

    def scores(self, release_id: str, env_key: str) -> dict[str, GoldenScore]:
        with self._connect() as db:
            rows = db.execute(
                """SELECT prompt_id, alignment, detail, generate_ms, blocked
                   FROM scores WHERE release_id=? AND env_key=? ORDER BY prompt_id""",
                (release_id, env_key),
            )
            return {
                prompt: GoldenScore(prompt, alignment, detail, ms, bool(blocked))
                for prompt, alignment, detail, ms, blocked in rows
            }

    def states(self) -> dict[str, str]:
        with self._connect() as db:
            return dict(db.execute("SELECT id,status FROM releases ORDER BY id"))

    def record_event(self, release_id: str, kind: str, details: dict) -> None:
        with self._connect(write=True) as db:
            self._event(db, release_id, kind, details=details)

    def events(self) -> list[dict]:
        with self._connect() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 100")
            events = [dict(row) for row in rows]
        for event in events:
            event["details"] = json.loads(event.pop("details_json"))
        return events
