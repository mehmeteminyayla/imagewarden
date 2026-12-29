"""Alerts go to the log, and to a webhook if one is set."""

import json
import logging
from collections import deque
from threading import Lock, Thread, get_ident

import httpx

log = logging.getLogger(__name__)


class Alerts:
    def __init__(self, webhook_url=None):
        self._url = str(webhook_url) if webhook_url else None
        self._pending = deque(maxlen=64)
        self._lock = Lock()
        self._worker = None

    def send(
        self,
        kind: str,
        release_id: str,
        reason: str | None = None,
        details: dict | None = None,
    ) -> None:
        event = {
            "kind": kind,
            "release_id": release_id,
            "reason": reason,
            "details": details or {},
        }
        log.warning(json.dumps(event))
        if not self._url:
            return
        with self._lock:
            if len(self._pending) == self._pending.maxlen:
                log.warning("Webhook queue full, alert recorded locally")
                return
            self._pending.append(" ".join(filter(None, [kind, release_id, reason])))
            if len(self._pending) == 1:
                try:
                    self._worker = Thread(
                        target=self._deliver, name="imagewarden-webhook", daemon=True
                    )
                    self._worker.start()
                except RuntimeError:
                    self._pending.clear()
                    log.warning("Cannot start webhook worker")

    def flush(self, timeout: float) -> None:
        if self._worker:
            self._worker.join(timeout)

    def _deliver(self):
        # httpx logs the full URL at INFO, and webhook URLs contain a secret.
        worker = get_ident()
        http_log = logging.getLogger("httpx")

        def hide_url(record):
            return record.thread != worker

        http_log.addFilter(hide_url)
        try:
            while True:
                try:
                    httpx.post(
                        self._url, json={"text": self._pending[0]}, timeout=5
                    ).raise_for_status()
                except (
                    httpx.HTTPError,
                    httpx.InvalidURL,
                    OSError,
                    RuntimeError,
                    ValueError,
                ):
                    log.warning("Webhook delivery failed")
                with self._lock:
                    self._pending.popleft()
                    if not self._pending:
                        return
        finally:
            http_log.removeFilter(hide_url)
