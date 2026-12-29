import json
import logging
from threading import Event, current_thread

import httpx

from imagewarden.alerts import Alerts


def test_alert_without_webhook_is_a_single_json_warning(caplog):
    Alerts().send("rolled_back", "trial", "latency", {"ratio": 1.8})
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert json.loads(record.getMessage()) == {
        "kind": "rolled_back",
        "release_id": "trial",
        "reason": "latency",
        "details": {"ratio": 1.8},
    }


def test_webhook_failure_is_private_and_does_not_stop_delivery(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="httpx")
    url = "https://example.test/secret-token"
    calls = []
    pending = Event()
    advance = Event()
    delivered = Event()

    def post(endpoint, *, json, timeout):
        logging.getLogger("httpx").info("HTTP Request: POST %s", endpoint)
        calls.append((endpoint, json, timeout, current_thread()))
        if len(calls) == 1:
            pending.set()
            if not advance.wait(3):
                return
            raise httpx.ConnectError(f"Failed posting to {url}")
        delivered.set()
        return httpx.Response(200, request=httpx.Request("POST", endpoint))

    monkeypatch.setattr(httpx, "post", post)
    alerts = Alerts(url)
    alerts.send("rolled_back", "trial", "quality")
    assert pending.wait(3)
    alerts.send("rejected", "next", "errors")
    advance.set()
    assert delivered.wait(3)
    assert len(calls) == 2
    for endpoint, payload, timeout, worker in calls:
        assert endpoint == url and timeout == 5
        assert payload.keys() == {"text"}
        assert worker.daemon and worker is calls[0][3]
    assert "trial" in calls[0][1]["text"]
    assert "errors" in calls[1][1]["text"]
    assert "secret-token" not in caplog.text
