from pathlib import Path

import pytest

from imagewarden.backends import FakeBackend
from imagewarden.calibration import measure
from imagewarden.cli import load_golden
from imagewarden.config import Settings, load_releases
from imagewarden.demo import scenarios
from imagewarden.registry import Registry
from imagewarden.safety import FakeClassifier


class Scorer:
    def score(self, prompt, image):
        return 0.5


def test_four_independent_scenarios_with_live_work(tmp_path):
    now = [0.0]

    def clock():
        return now[0]

    def advance(t):
        now[0] += t

    settings = Settings(
        api_key="test", admin_key="admin", db_path=tmp_path / "db", min_probation_s=0.0
    )
    releases = {
        k: v.model_copy(update={"width": 32, "height": 32})
        for k, v in load_releases(Path("releases")).items()
    }
    stable = releases["klein-4step"]
    registry = Registry(settings.db_path, clock=clock)
    registry.register(stable)
    registry.bootstrap(stable.id)
    backend = FakeBackend(
        delay={k: (0.04 if r.steps == 12 else 0.01) for k, r in releases.items()},
        blur={"klein-1step": 1.5},
        clock=clock,
        wait=advance,
    )
    classifier = FakeClassifier()
    scorer = Scorer()
    golden = load_golden()
    baseline = measure(
        stable, golden, backend, classifier, scorer, settings, clock=clock
    )
    for score in baseline.values():
        registry.save_score(stable.id, "fake", score)
    cal = {
        "valid": True,
        "env_key": "fake",
        "stable_digest": stable.digest,
        "bad_digest": releases["klein-1step"].digest,
        "margins": {"alignment": 0.01, "detail": 0.1},
    }

    def run():
        return dict(
            scenarios(
                registry,
                releases,
                golden,
                settings,
                backend,
                classifier,
                scorer,
                cal,
                clock=clock,
            )
        )

    results = run()
    assert {name: r["outcome"] for name, r in results.items()} == {
        "A": "rejected",
        "B": "rolled_back",
        "C": "rolled_back",
        "D": "stable",
    }
    assert results["A"]["candidate_responses"] == 0
    assert results["B"]["reason"] == "quality"
    assert results["C"]["reason"] == "latency"
    assert results["D"]["rollback_s"] is None
    for result in results.values():
        assert result["matches_expected"]
        assert result["failed_requests"] == 0
        assert result["detection_s"] >= 0
        assert result["generate_p95_ms"] >= result["generate_p50_ms"] > 0
        assert len(result["generate_ms"]) >= 20
    assert registry.states() == {"klein-4step": "stable"}
    cal["env_key"] = "stale"
    with pytest.raises(ValueError, match="calibration"):
        run()
