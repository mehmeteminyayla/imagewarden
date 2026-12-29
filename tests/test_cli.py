import json
from pathlib import Path

import httpx
import pytest

from imagewarden import cli
from imagewarden.backends import FakeBackend
from imagewarden.config import load_releases
from imagewarden.registry import Registry
from imagewarden.safety import FakeClassifier


def test_pinned_release_variants():
    releases = load_releases(Path("releases"))
    expected = {
        "klein-4step": 4,
        "klein-4step-b": 4,
        "klein-1step": 1,
        "klein-12step": 12,
    }
    assert {k: v.steps for k, v in releases.items()} == expected
    assert len({r.weights_key for r in releases.values()}) == 1
    for key, release in releases.items():
        assert release == releases["klein-4step"].model_copy(
            update={"steps": expected[key], "id": key}
        )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "db"))
    monkeypatch.setenv("API_KEY", "client-test")
    monkeypatch.setenv("ADMIN_KEY", "admin-test")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "releases").mkdir()
    (tmp_path / "golden").mkdir()
    prompts = [
        {
            "id": str(i),
            "seed": i,
            "split": "gate" if i < 20 else "probe",
            "prompt": "vase",
        }
        for i in range(60)
    ]
    (tmp_path / "golden/prompts.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in prompts)
    )
    for name in ("base", "bad"):
        spec = {
            "id": name,
            "repo": "org/model",
            "revision": "b" * 40,
            "dtype": "bfloat16",
            "steps": 4,
            "guidance_scale": 1.0,
            "width": 32,
            "height": 32,
        }
        (tmp_path / "releases" / f"{name}.yaml").write_text(json.dumps(spec))

    class Scorer:
        def score(self, prompt, image):
            return float(image.getpixel((0, 0))[0]) / 255

    backend = FakeBackend()
    monkeypatch.setattr(
        cli, "components", lambda settings: (backend, FakeClassifier(), Scorer())
    )
    return backend


def test_bootstrap_and_reject_ineffective_calibration(workspace):
    assert cli.main(["bootstrap", "base"]) == 0
    registry = Registry(Path("db"))
    assert registry.stable().id == "base"
    assert len(registry.scores("base", "fake")) == 60
    assert cli.main(["calibrate", "--bad", "bad"]) != 0
    result = json.loads(Path("calibration.json").read_text())
    assert result["valid"] is False and result["env_key"] == "fake"
    assert len(result["scores"]["bad"]) == 60
    workspace.blur["bad"] = 1.5
    assert cli.main(["calibrate", "--bad", "bad"]) == 0
    assert json.loads(Path("calibration.json").read_text())["valid"] is True


def test_serve_uses_single_local_worker_and_rejects_missing_calibration(
    workspace, monkeypatch
):
    from fastapi.testclient import TestClient

    assert cli.main(["bootstrap", "base"]) == 0

    def run(app, host, port, workers):
        assert host == "127.0.0.1" and workers == 1
        with TestClient(app) as client:
            assert client.get("/readyz").status_code == 200
            response = client.post(
                "/admin/releases/bad/promote",
                json={},
                headers={"Authorization": "Bearer admin-test"},
            )
            assert response.status_code == 409

    monkeypatch.setattr(cli.uvicorn, "run", run)
    assert cli.main(["serve"]) == 0


def test_promote_waits_for_terminal_state(workspace, monkeypatch, capsys):
    def send(request):
        if request.method == "POST":
            assert request.headers["Authorization"] == "Bearer admin-test"
            assert json.loads(request.content) == {"skip_gate": False}
            # The server answers only after it has downloaded the weights.
            assert request.extensions["timeout"]["read"] is None
            return httpx.Response(202, json={})
        assert request.headers["Authorization"] == "Bearer client-test"
        return httpx.Response(200, json={"releases": {"bad": "rejected"}})

    client = httpx.Client(
        transport=httpx.MockTransport(send), base_url="http://127.0.0.1:8000"
    )
    monkeypatch.setattr(cli.httpx, "Client", lambda **kwargs: client)
    assert cli.main(["promote", "bad"]) != 0
    assert "rejected" in capsys.readouterr().out


def test_missing_cuda_stops_before_loading_weights(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(
        cli, "FalconsaiClassifier", lambda: pytest.fail("model download")
    )
    with pytest.raises(SystemExit, match="CUDA"):
        cli.components(None)


def test_server_registers_new_files_when_promoting_without_restart(
    workspace, monkeypatch
):
    from fastapi.testclient import TestClient

    assert cli.main(["bootstrap", "base"]) == 0

    def run(app, **kwargs):
        with TestClient(app) as client:
            spec = json.loads(Path("releases/bad.yaml").read_text())
            spec["id"] = "new"
            path = Path("releases/new.yaml")
            path.write_text(json.dumps(spec))
            request = {"headers": {"Authorization": "Bearer admin-test"}, "json": {}}
            # Calibration is missing, but the new release should be registered immediately.
            assert (
                client.post("/admin/releases/new/promote", **request).status_code == 409
            )
            assert Registry(Path("db")).states()["new"] == "registered"
            spec["steps"] = 12
            path.write_text(json.dumps(spec))
            response = client.post("/admin/releases/new/promote", **request)
            assert response.status_code == 409
            assert "different content" in response.json()["reason"]

    monkeypatch.setattr(cli.uvicorn, "run", run)
    assert cli.main(["serve"]) == 0


def test_serve_exits_nonzero_after_the_worker_dies(workspace, monkeypatch):
    import signal
    import sqlite3

    from fastapi.testclient import TestClient

    assert cli.main(["bootstrap", "base"]) == 0
    signals = []
    monkeypatch.setattr(cli.os, "kill", lambda pid, number: signals.append(number))

    def broken(self):
        raise sqlite3.OperationalError("disk full")

    def run(app, **kwargs):
        with TestClient(app) as client:
            monkeypatch.setattr(Registry, "serving", broken)
            response = client.post(
                "/v1/images",
                headers={"Authorization": "Bearer client-test"},
                json={"prompt": "vase"},
            )
            assert response.status_code == 500

    monkeypatch.setattr(cli.uvicorn, "run", run)
    assert cli.main(["serve"]) == 1
    assert signals == [signal.SIGINT]
