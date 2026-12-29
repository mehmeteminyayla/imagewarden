from threading import Event

import pytest
from support import start_with_baseline

from imagewarden.backends import FakeBackend
from imagewarden.config import Release, Settings
from imagewarden.engine import Engine
from imagewarden.registry import InvalidTransition, Registry
from imagewarden.safety import FakeClassifier


@pytest.fixture
def monitor(tmp_path):
    now = [0.0]

    def advance(t):
        now[0] += t

    def clock():
        return now[0]

    class Scorer:
        def score(self, prompt, image):
            return 0.3

    registry = Registry(tmp_path / "test.db")
    base = Release(
        id="base",
        repo="test/model",
        revision="a" * 40,
        dtype="bfloat16",
        width=32,
        height=32,
        steps=4,
        guidance_scale=1,
    )
    registry.register(base)
    registry.register(base.model_copy(update={"id": "trial"}))
    registry.bootstrap(base.id)
    backend = FakeBackend(
        delay={"base": 0.01, "trial": 0.01}, clock=clock, wait=advance
    )
    golden = [
        {
            "id": str(i),
            "prompt": "pear",
            "seed": i,
            "split": "gate" if i < 20 else "probe",
        }
        for i in range(60)
    ]
    engine = Engine(
        Settings(api_key="client", admin_key="admin"),
        registry,
        backend,
        FakeClassifier(),
        Scorer(),
        golden,
        None,
        clock,
        calibration={
            "env_key": "fake",
            "stable_digest": base.digest,
            "margins": {"alignment": 0.01, "detail": 0.2},
        },
    )
    yield engine, advance
    engine.stop()


def test_rescore_new_environment_then_detect_daily_regression(monitor, monkeypatch):
    engine, advance = monitor
    start_with_baseline(engine)
    baseline = engine.registry.scores("base", "fake")
    assert len(baseline) == 60
    engine.backend.blur["base"] = 2
    alert = Event()

    def sent(kind, *args, **kwargs):
        if kind == "stable_regression":
            alert.set()

    monkeypatch.setattr(engine.alerts, "send", sent)
    advance(86400)
    engine.submit("pear", 1).result(5)
    assert alert.wait(5)
    assert engine.registry.scores("base", "fake") == baseline
    assert engine.registry.events()[0]["kind"] == "stable_regression"
    assert engine.registry.serving().id == "base"


def test_restart_recovery_and_manual_rollback(monitor):
    engine, _ = monitor
    registry = engine.registry
    registry.begin("trial", skip_gate=False)
    start_with_baseline(engine)
    assert registry.events()[0]["reason"] == "restart"
    registry.register(registry.stable().model_copy(update={"id": "other"}))
    engine.promote("other", skip_gate=True)
    with pytest.raises(InvalidTransition):
        engine.promote("other", skip_gate=False)
    assert engine.rollback() == "other"
    assert registry.events()[0]["reason"] == "manual"
    assert engine.submit("pear", 1).result(5).release_id == "base"


def test_golden_block_rate_can_trigger_rollback(monitor):
    engine, _ = monitor
    start_with_baseline(engine)
    engine.classifier.probability = 1.0
    engine.promote("trial", skip_gate=True)
    assert engine.wait_for_idle(timeout=5)
    assert engine.registry.events()[0]["reason"] == "safety_regression"
