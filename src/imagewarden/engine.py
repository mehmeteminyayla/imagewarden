"""Bounded live queue and single-owner pipeline worker."""

import base64
import hashlib
import io
import logging
import secrets
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from uuid import uuid4

from PIL import PngImagePlugin

from .backends import GenerationFailed, GenerationTimeout
from .metrics import Metrics
from .quality import is_degenerate
from .registry import InvalidTransition
from .safety import is_blocked

log = logging.getLogger(__name__)


class QueueFull(RuntimeError):
    pass


class JobError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class GenerationResult:
    id: str
    release_id: str
    seed: int
    image_b64: str
    timings_ms: dict[str, float]


@dataclass
class Generation:
    prompt: str
    seed: int
    timings: dict[str, float] = field(default_factory=dict)
    stage: str = "generate"

    def run(self, release, backend, classifier, settings, clock):
        started = clock()
        image = backend.generate(
            release, self.prompt, self.seed, started + settings.timeout_s
        )
        generated = clock()
        self.timings["generate"] = (generated - started) * 1000
        if generated - started >= settings.timeout_s:
            raise GenerationTimeout
        flat = is_degenerate(image)
        self.stage = "safety"
        blocked = is_blocked(classifier, image, settings.nsfw_threshold)
        self.timings["safety"] = (clock() - generated) * 1000
        self.stage = "checked"
        if flat:
            raise GenerationFailed("Degenerate image")
        return image, blocked

    def response(self, release, image, clock, submitted):
        self.stage = "encode"
        start = clock()
        info = PngImagePlugin.PngInfo()
        info.add_text("ai_generated", "true")
        info.add_text("release_id", release.id)
        output = io.BytesIO()
        image.save(output, format="PNG", pnginfo=info)
        data = base64.b64encode(output.getvalue()).decode("ascii")
        end = clock()
        self.timings.update(encode=(end - start) * 1000, total=(end - submitted) * 1000)
        return GenerationResult(uuid4().hex, release.id, self.seed, data, self.timings)


class Engine:
    def __init__(
        self,
        settings,
        registry,
        backend,
        classifier,
        scorer,
        golden,
        alerts,
        clock=time.perf_counter,
    ):
        self.settings = settings
        self.registry = registry
        self.backend = backend
        self.classifier = classifier
        self.scorer = scorer
        self.golden = golden
        self.alerts = alerts
        self.clock = clock
        self.metrics = Metrics()
        self._condition = threading.Condition()
        self._queue = deque()
        self._stopping = False
        self._started = Future()
        self._thread = threading.Thread(target=self._run, name="imagewarden-gpu")

    @property
    def alive(self):
        return self._thread.is_alive()

    @property
    def ready(self):
        return (
            self.alive
            and not self._stopping
            and self._started.done()
            and self._started.result()
        )

    def start(self) -> None:
        self._thread.start()
        self._started.result()

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            while self._queue:
                self._queue.popleft()[2].cancel()
            self.metrics.queue.set(0)
            self._condition.notify()
        if self.alive:
            self._thread.join()

    def submit(self, prompt: str, seed: int | None) -> Future[GenerationResult]:
        with self._condition:
            if not self.ready:
                raise JobError("generation_failed")
            if len(self._queue) >= self.settings.queue_size:
                self._queue = deque(
                    job for job in self._queue if not job[2].cancelled()
                )
                if len(self._queue) >= self.settings.queue_size:
                    self.metrics.requests.labels("none", "queue_full").inc()
                    raise QueueFull
            future = Future()
            job = Generation(prompt, seed if seed is not None else secrets.randbits(32))
            self._queue.append((job, self.clock(), future))
            self.metrics.queue.set(len(self._queue))
            self._condition.notify()
            return future

    def promote(self, release_id: str, skip_gate: bool) -> None:
        raise InvalidTransition("Calibration required")

    def rollback(self):
        raise InvalidTransition("No candidate")

    def _run(self):
        try:
            self.registry.recover_on_start()
            stable = self.registry.stable()
            if stable and self.classifier:
                self.backend.prepare(stable)
        except Exception as exc:  # noqa: BLE001 - GPU job boundary, never log prompt data.
            log.error("Startup failed: %s", type(exc).__name__)
            self._started.set_exception(exc)
            return
        self._started.set_result(stable is not None and self.classifier is not None)
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stopping or self._queue)
                if self._stopping:
                    return
                job, submitted, future = self._queue.popleft()
                self.metrics.queue.set(len(self._queue))
            if future.set_running_or_notify_cancel():
                self._live(job, submitted, future)

    def _live(self, job, submitted, future):
        job.timings["queue"] = (self.clock() - submitted) * 1000
        release_id = "none"
        code = "ok"
        try:
            release = self.registry.serving()
            release_id = release.id
            image, blocked = job.run(
                release, self.backend, self.classifier, self.settings, self.clock
            )
            if blocked:
                code = "output_blocked"
                log.warning(
                    "Output blocked release=%s prompt_sha256=%s",
                    release_id,
                    hashlib.sha256(job.prompt.encode()).hexdigest(),
                )
            else:
                result = job.response(release, image, self.clock, submitted)
        except Exception as exc:  # noqa: BLE001 - GPU job boundary, never log prompt data.
            if job.stage == "safety":
                code = "safety_unavailable"
                self.registry.record_event(release_id, code, {})
            elif isinstance(exc, GenerationTimeout):
                code = "timeout"
            else:
                code = "generation_failed"
            log.error(
                "Job failed release=%s stage=%s error=%s",
                release_id,
                job.stage,
                type(exc).__name__,
            )

        for stage, ms in job.timings.items():
            self.metrics.stage.labels(release_id, stage).observe(ms / 1000)
        self.metrics.requests.labels(release_id, code).inc()
        if code == "ok":
            future.set_result(result)
        else:
            future.set_exception(JobError(code))
