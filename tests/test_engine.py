import threading

import pytest
from PIL import Image

from imagewarden.backends import FakeBackend
from imagewarden.config import Release, Settings
from imagewarden.engine import Engine, JobError, QueueFull
from imagewarden.registry import Registry
from imagewarden.safety import FakeClassifier


@pytest.fixture
def engine(tmp_path):
    registry = Registry(tmp_path / "db")
    registry.register(
        Release(
            id="base",
            repo="example/model",
            revision="b" * 40,
            dtype="bfloat16",
            steps=4,
            guidance_scale=1.0,
            width=32,
            height=32,
        )
    )
    registry.bootstrap("base")
    engine = Engine(
        Settings(api_key="test", admin_key="admin", queue_size=1),
        registry,
        FakeBackend(),
        FakeClassifier(),
        None,
        [],
        None,
    )
    engine.start()
    yield engine
    engine.stop()
    assert not engine.alive and not engine.ready


def test_cancel_waiting_skips_generation(engine, monkeypatch):
    entered = threading.Event()
    resume = threading.Event()
    calls = []
    generate = engine.backend.generate

    def pause(release, prompt, seed, deadline):
        calls.append(prompt)
        entered.set()
        assert resume.wait(5)
        return generate(release, prompt, seed, deadline)

    monkeypatch.setattr(engine.backend, "generate", pause)
    active = engine.submit("first", 1)
    try:
        assert entered.wait(5)
        waiting = engine.submit("cancel", 2)
        with pytest.raises(QueueFull):
            engine.submit("overflow", 3)
        assert waiting.cancel()
        final = engine.submit("last", 4)
    finally:
        resume.set()
    assert active.result(5).seed == 1 and final.result(5).seed == 4
    assert calls == ["first", "last"]


def test_degenerate_image_never_returned(engine, monkeypatch):
    monkeypatch.setattr(
        engine.backend, "generate", lambda *args: Image.new("RGB", (32, 32))
    )
    with pytest.raises(JobError, match="generation_failed"):
        engine.submit("flat", 0).result(5)
    assert engine.alive


def test_arbitrary_classifier_error_fails_closed(engine, monkeypatch, caplog):
    def broken(image):
        raise KeyError("internal detail")

    monkeypatch.setattr(engine.classifier, "nsfw_probability", broken)
    with pytest.raises(JobError, match="safety_unavailable"):
        engine.submit("private prompt", 0).result(5)
    assert "private prompt" not in caplog.text
    assert engine.registry.events()[0]["kind"] == "safety_unavailable"
    assert engine.registry.states() == {"base": "stable"}


def test_event_write_failure_still_resolves_classifier_failure(engine, monkeypatch):
    import sqlite3

    def broken(*args):
        raise sqlite3.OperationalError("database full")

    monkeypatch.setattr(engine.registry, "record_event", broken)
    engine.classifier.fail = True
    with pytest.raises(JobError, match="safety_unavailable"):
        engine.submit("private", 1).result(1)
