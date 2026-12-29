import asyncio
import base64
from concurrent.futures import Future
from io import BytesIO
from threading import Event
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from imagewarden.app import create_app
from imagewarden.backends import FakeBackend, GenerationTimeout
from imagewarden.config import Release, Settings
from imagewarden.engine import Engine
from imagewarden.registry import Registry
from imagewarden.safety import FakeClassifier

CLIENT = {"Authorization": "Bearer test-client"}
ADMIN = {"Authorization": "Bearer test-admin"}
PROMPT = "A green apple on a white plate"


@pytest.fixture
def service(tmp_path):
    settings = Settings(
        api_key="test-client",
        admin_key="test-admin",
        db_path=tmp_path / "db",
        queue_size=1,
        nsfw_threshold=0.5,
    )
    registry = Registry(settings.db_path)
    release = Release(
        id="base",
        repo="test/model",
        revision="a" * 40,
        dtype="bfloat16",
        steps=4,
        guidance_scale=1,
        width=32,
        height=32,
    )
    registry.register(release)
    registry.register(release.model_copy(update={"id": "trial"}))
    registry.bootstrap("base")
    backend, classifier = FakeBackend(), FakeClassifier()
    engine = Engine(settings, registry, backend, classifier, None, [], None)
    with TestClient(create_app(engine, settings)) as client:
        yield client, engine, backend, classifier


@pytest.mark.parametrize("seed", [0, 2**32 - 1, None])
def test_image_has_metadata_and_timings(service, seed):
    client, *_ = service
    response = client.post(
        "/v1/images", headers=CLIENT, json={"prompt": PROMPT, "seed": seed}
    )
    assert response.status_code == 200
    result = response.json()
    assert result["id"] and result["release_id"] == "base"
    assert result["seed"] == seed if seed is not None else 0 <= result["seed"] < 2**32
    assert set(result["timings_ms"]) == {
        "queue",
        "generate",
        "safety",
        "encode",
        "total",
    }
    assert min(result["timings_ms"].values()) >= 0
    image = Image.open(BytesIO(base64.b64decode(result["image_b64"])))
    assert image.format == "PNG"
    assert image.info["ai_generated"] == "true"
    assert image.info["release_id"] == "base"
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "imagewarden_stage_seconds" in metrics.text
    assert "imagewarden_requests_total" in metrics.text
    assert PROMPT not in metrics.text and result["id"] not in metrics.text


@pytest.mark.parametrize(
    "params",
    [
        {"prompt": ""},
        {"prompt": "a" * 1001},
        {"seed": -1},
        {"seed": 2**32},
        {"seed": True},
        {"steps": 1},
        {"width": 128},
    ],
)
def test_rejects_invalid_parameters(service, params):
    client, *_ = service
    response = client.post(
        "/v1/images", headers=CLIENT, json={"prompt": PROMPT, **params}
    )
    assert response.status_code == 422


def test_auth_and_admin(service, monkeypatch):
    client, engine, *_ = service
    path = "/admin/releases/trial/promote"
    for response in [
        client.post("/v1/images", json={"prompt": PROMPT}),
        client.get("/v1/releases", headers=ADMIN),
        client.get("/admin/events", headers=CLIENT),
        client.post("/admin/rollback", headers=CLIENT),
        client.post(path, headers=CLIENT, json={}),
    ]:
        assert response.status_code == 401
        assert response.json() == {"code": "unauthorized"}
    assert client.get("/admin/events", headers=ADMIN).json()[0]["kind"] == "stable"
    assert client.get("/v1/releases", headers=CLIENT).json() == {
        "serving": "base",
        "releases": {"base": "stable", "trial": "registered"},
    }
    assert client.post("/admin/rollback", headers=ADMIN).status_code == 409
    assert client.post(path, headers=ADMIN, json={}).status_code == 409
    promote = Mock()
    monkeypatch.setattr(engine, "promote", promote)
    assert (
        client.post(path, headers=ADMIN, json={"skip_gate": False}).status_code == 202
    )
    promote.assert_called_once_with("trial", False)


def test_health_and_readiness(service):
    client, *_ = service
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200


def test_unstarted_service_is_unavailable(tmp_path):
    settings = Settings(api_key="test-client", admin_key="test-admin")
    engine = Engine(
        settings,
        Registry(tmp_path / "db"),
        FakeBackend(),
        FakeClassifier(),
        None,
        [],
        None,
    )
    client = TestClient(create_app(engine, settings))
    assert client.get("/healthz").status_code == 503
    assert client.get("/readyz").status_code == 503
    with client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        response = client.post("/v1/images", headers=CLIENT, json={"prompt": PROMPT})
        assert response.status_code == 500
        assert response.json() == {"code": "generation_failed"}


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        ("block", 422, "output_blocked"),
        ("classifier", 503, "safety_unavailable"),
        ("timeout", 504, "timeout"),
        ("backend", 500, "generation_failed"),
        ("degenerate", 500, "generation_failed"),
    ],
)
def test_error_responses_never_expose_images_or_scores(
    service, monkeypatch, failure, status, code, caplog
):
    client, _, backend, classifier = service
    if failure == "block":
        classifier.probability = 0.5
    elif failure == "classifier":
        classifier.fail = True
    elif failure == "timeout":
        monkeypatch.setattr(backend, "generate", Mock(side_effect=GenerationTimeout))
    elif failure == "backend":
        backend.failure.add("base")
    else:
        monkeypatch.setattr(
            backend, "generate", Mock(return_value=Image.new("RGB", (32, 32)))
        )
    response = client.post("/v1/images", headers=CLIENT, json={"prompt": PROMPT})
    assert response.status_code == status
    assert response.json() == {"code": code}
    assert PROMPT not in caplog.text


def test_queue_full(service, monkeypatch):
    client, engine, backend, _ = service
    started, finish = Event(), Event()
    generate = backend.generate

    def held(*args, **kwargs):
        started.set()
        assert finish.wait(5)
        return generate(*args, **kwargs)

    monkeypatch.setattr(backend, "generate", held)
    active = engine.submit(PROMPT, 1)
    try:
        assert started.wait(5)
        waiting = engine.submit(PROMPT, 2)
        response = client.post("/v1/images", headers=CLIENT, json={"prompt": PROMPT})
        assert response.status_code == 429
        assert response.json() == {"code": "queue_full"}
        assert int(response.headers["Retry-After"]) > 0
    finally:
        finish.set()
    active.result(timeout=5)
    waiting.result(timeout=5)


def test_http_disconnect_cancels_queued_job(service, monkeypatch):
    client, engine, *_ = service
    pending = Future()
    monkeypatch.setattr(engine, "submit", Mock(return_value=pending))
    messages = iter(
        [
            {"type": "http.request", "body": b'{"prompt":"apple"}'},
            {"type": "http.disconnect"},
        ]
    )

    async def receive():
        return next(messages)

    async def send(message):
        pass

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/images",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer test-client"),
        ],
    }
    asyncio.run(asyncio.wait_for(client.app(scope, receive, send), timeout=5))
    assert pending.cancelled()
