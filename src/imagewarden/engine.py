"""The request queue and the one thread that uses the GPU."""

import base64
import hashlib
import io
import logging
import math
import secrets
import sqlite3
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from uuid import uuid4

from PIL import PngImagePlugin

from .alerts import Alerts
from .backends import GenerationFailed, GenerationTimeout
from .config import Release
from .decisions import ProbationStats, Verdict, decide
from .evaluation import latency_ratio, quality_verdicts, valid_margins
from .metrics import Metrics
from .quality import detail_score, is_degenerate
from .registry import GoldenScore, InvalidTransition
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

    def score(self, prompt_id, image, blocked, scorer):
        self.stage = "scoring"
        alignment = scorer.score(self.prompt, image)
        detail = detail_score(image)
        if not math.isfinite(alignment) or not math.isfinite(detail):
            raise ValueError("Non-finite quality score")
        return GoldenScore(
            prompt_id, alignment, detail, self.timings["generate"], blocked
        )

    def response(self, release, image, clock, submitted):
        self.stage = "encode"
        start = clock()
        info = PngImagePlugin.PngInfo()
        info.add_text("ai_generated", "true")
        info.add_text("release_id", release.id)
        output = io.BytesIO()
        # The GPU sits idle during this, so prefer speed over file size.
        image.save(output, format="PNG", pnginfo=info, compress_level=1)
        data = base64.b64encode(output.getvalue()).decode("ascii")
        end = clock()
        self.timings.update(encode=(end - start) * 1000, total=(end - submitted) * 1000)
        return GenerationResult(uuid4().hex, release.id, self.seed, data, self.timings)


@dataclass
class Trial:
    release: Release
    gating: bool
    started: float
    prepared: bool = False
    outcomes: deque = field(default_factory=lambda: deque(maxlen=20))
    generate_ms: list[float] = field(default_factory=list)
    scores: dict[str, GoldenScore] = field(default_factory=dict)
    quality: dict[str, Verdict] = field(default_factory=dict)
    extra_blocked: int = 0

    def decision(self, baseline, now, duration):
        return decide(
            ProbationStats(
                recent_outcomes=tuple(self.outcomes),
                latency_ratio=latency_ratio(baseline, self.generate_ms),
                max_latency_ratio=self.release.max_latency_ratio,
                quality=tuple(self.quality.values()),
                extra_blocked=self.extra_blocked,
                probe_done=not self.gating and len(self.scores) == 60,
                elapsed_s=now - self.started,
                min_duration_s=duration,
            )
        )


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
        *,
        calibration=None,
        on_failure=None,
    ):
        self.settings = settings
        self.registry = registry
        self.backend = backend
        self.classifier = classifier
        self.scorer = scorer
        self.golden = sorted(golden, key=lambda p: p["split"] != "gate")
        self.alerts = alerts or Alerts(settings.alert_webhook_url)
        self._calibration = calibration
        self.on_failure = on_failure
        self.failed = False
        self._trial = None
        self.last_outcome = None
        self._manual = None
        self._baseline = {}
        self._monitor = {}
        self._next_monitor = 0.0
        self._retry_at = 0.0
        self._live_since_probe = 0
        self._live_counts = {}
        self._classifier_failures = 0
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
            self._condition.notify_all()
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
            self._condition.notify_all()
            return future

    def wait_for_idle(self, timeout=None):
        with self._condition:
            self._condition.wait_for(
                lambda: self._trial is None or self._stopping, timeout
            )
            if self._stopping and self._trial:
                raise RuntimeError("Worker stopped during evaluation")
            return self._trial is None

    def _check_promotable(self):
        if (
            not self.ready
            or not self._margins
            or self._calibration.get("stable_digest") != self._stable.digest
            or len(self._baseline) != 60
        ):
            raise InvalidTransition(
                "Calibration and scores for the current stable release required"
            )
        if self._trial:
            raise InvalidTransition("Candidate already exists")

    def fetch(self, release: Release) -> None:
        """Download weights before the GPU thread has to stop for them."""
        with self._condition:
            self._check_promotable()
        try:
            self.backend.fetch(release)
        except (OSError, ValueError) as exc:
            raise InvalidTransition("Cannot download release") from exc

    def promote(self, release_id: str, skip_gate: bool) -> None:
        with self._condition:
            self._check_promotable()
            self.registry.begin(release_id, skip_gate=skip_gate)
            self.last_outcome = None
            self._trial = Trial(self.registry.candidate(), not skip_gate, self.clock())
            self._retry_at = 0
            self._condition.notify_all()

    def rollback(self):
        with self._condition:
            if not self.ready or not self._trial or self._manual:
                raise InvalidTransition("No available candidate")
            self._manual = request = Future()
            self._condition.notify_all()
        return request.result()

    def _alert(self, kind, release_id, details=None):
        try:
            self.registry.record_event(release_id, kind, details or {})
        except sqlite3.Error:
            log.error("Event persistence failed for %s", kind)
        self.alerts.send(kind, release_id, details=details)

    def _classifier_failed(self, release_id):
        self._classifier_failures += 1
        if self._classifier_failures % 20 == 1:
            self._alert(
                "safety_unavailable",
                release_id,
                {"failures": self._classifier_failures},
            )

    def _run(self):
        try:
            recovered = self.registry.recover_on_start()
            self._stable = self.registry.stable()
            self._env = self.backend.env_key()
            self._margins = valid_margins(self._calibration, self._env)
            if self._stable and self.classifier is not None:
                self.backend.prepare(self._stable)
                saved = self.registry.scores(self._stable.id, self._env)
                if self.golden and all(p["id"] in saved for p in self.golden):
                    self._baseline = {p["id"]: saved[p["id"]] for p in self.golden}
            if recovered:
                self.metrics.rollbacks.labels(recovered, "restart").inc()
                self.alerts.send("rolled_back", recovered, "restart")
        except Exception as exc:  # noqa: BLE001
            log.error("Startup failed: %s", type(exc).__name__)
            self._started.set_exception(exc)
            return
        self._started.set_result(
            self._stable is not None and self.classifier is not None
        )
        try:
            while True:
                work = self._next()
                if work is None:
                    return
                kind, trial, payload = work
                if kind == "live":
                    try:
                        self._live(*payload, trial)
                    finally:
                        future = payload[2]
                        if not future.done():
                            future.set_exception(JobError("generation_failed"))
                elif kind == "manual":
                    self._finish(trial, "manual")
                elif kind == "prepare":
                    self._prepare(trial)
                elif kind == "check":
                    self._decide(trial)
                else:
                    self._probe(trial)
        except Exception as exc:
            self.failed = True
            log.exception("GPU worker stopped")
            self.alerts.send(
                "worker_stopped",
                self._stable.id if self._stable else "none",
                type(exc).__name__,
            )
        finally:
            with self._condition:
                self._stopping = True
                if self._manual:
                    self._manual.set_exception(InvalidTransition("Worker stopped"))
                while self._queue:
                    future = self._queue.popleft()[2]
                    if future.set_running_or_notify_cancel():
                        future.set_exception(JobError("generation_failed"))
                self._condition.notify_all()
            if self.failed and self.on_failure:
                self.on_failure()

    def _next(self):
        with self._condition:
            while not self._stopping:
                trial = self._trial
                now = self.clock()
                if self._manual:
                    return "manual", trial, None
                if trial and not trial.prepared:
                    return "prepare", trial, None
                due = self._next_monitor if self.ready and self.golden else math.inf
                quota = 5
                if trial:
                    due = self._retry_at
                    if trial.gating:
                        quota = (
                            1
                            if trial.release.weights_key == self._stable.weights_key
                            else 0
                        )
                    if len(trial.scores) == 60:
                        due = trial.started + self.settings.min_probation_s
                        if now >= due:
                            return "check", trial, None
                if now >= due and (not self._queue or self._live_since_probe >= quota):
                    self._live_since_probe = 0
                    return "probe", trial, None
                if self._queue:
                    # Do this before taking the job, or a database error would lose it.
                    serving = self.registry.serving()
                    job, submitted, future = self._queue.popleft()
                    self.metrics.queue.set(len(self._queue))
                    if future.set_running_or_notify_cancel():
                        if quota == 0:
                            # The classifier is down and the candidate is loaded, so stable cannot answer.
                            future.set_exception(JobError("safety_unavailable"))
                            self.metrics.requests.labels(
                                self._stable.id, "safety_unavailable"
                            ).inc()
                            continue
                        self._live_since_probe += 1
                        return "live", trial, (job, submitted, future, serving)
                    continue
                self._condition.wait(None if math.isinf(due) else max(0, due - now))

    def _prepare(self, trial):
        trial.started = self.clock()
        try:
            self.backend.prepare(trial.release)
        except Exception as exc:  # noqa: BLE001
            log.error("Candidate preparation failed: %s", type(exc).__name__)
            self._finish(trial, "errors")
            return
        trial.prepared = True
        if not trial.gating:
            trial.started = self.clock()

    def _gate_interruption(self, trial):
        if trial.gating and trial.release.weights_key != self._stable.weights_key:
            self.registry.record_event(
                trial.release.id,
                "gate_interruption",
                {"seconds": self.clock() - trial.started},
            )

    def _probe(self, trial):
        release = trial.release if trial else self._stable
        scores = trial.scores if trial else self._monitor
        prompt = self.golden[len(scores)]
        job = Generation(prompt["prompt"], prompt["seed"])
        try:
            image, blocked = job.run(
                release, self.backend, self.classifier, self.settings, self.clock
            )
            self._classifier_failures = 0
            score = job.score(prompt["id"], image, blocked, self.scorer)
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Probe failed release=%s stage=%s error=%s",
                release.id,
                job.stage,
                type(exc).__name__,
            )
            if job.stage == "safety":
                self._classifier_failed(release.id)
            if not trial:
                if job.stage != "safety":
                    self._alert("stable_regression", release.id, {"stage": job.stage})
                self._next_monitor = self.clock() + 60
            elif job.stage == "scoring":
                self._finish(trial, "inconclusive")
            elif job.stage == "safety":
                self._retry_at = self.clock() + 5
            else:
                trial.outcomes.append(True)
                self._decide(trial)
            return
        scores[score.prompt_id] = score
        for metric in ("alignment", "detail"):
            self.metrics.quality.labels(release.id, metric).set(getattr(score, metric))
        if not trial:
            if len(scores) == len(self.golden):
                self._complete_monitor(scores)
            return
        self.registry.save_score(release.id, self._env, score)
        trial.generate_ms.append(score.generate_ms)
        trial.outcomes.append(False)
        trial.extra_blocked += score.blocked - self._baseline[score.prompt_id].blocked
        if len(scores) >= 20 and len(scores) % 5 == 0:
            trial.quality = quality_verdicts(self._baseline, scores, self._margins)
        self._decide(trial)

    def _complete_monitor(self, scores):
        if not self._baseline:
            for score in scores.values():
                self.registry.save_score(self._stable.id, self._env, score)
            self._baseline = scores
        elif self._margins:
            verdicts = quality_verdicts(self._baseline, scores, self._margins)
            if Verdict.WORSE in verdicts.values():
                self._alert("stable_regression", self._stable.id, verdicts)
        self._monitor = {}
        self._next_monitor = self.clock() + 86400

    def _decide(self, trial):
        action, reason = trial.decision(
            self._baseline, self.clock(), self.settings.min_probation_s
        )
        if action != "wait":
            self._finish(trial, reason, healthy=action == "finalize")
        elif trial.gating and len(trial.scores) == 20:
            self.registry.to_probation(trial.release.id)
            self._gate_interruption(trial)
            trial.gating = False
            trial.started = self.clock()

    def _finish(self, trial, reason, healthy=False):
        start = self.clock()
        release = trial.release
        rollback_s = None
        shared = release.weights_key == self._stable.weights_key
        if healthy:
            self.registry.finalize()
            if not shared:
                self.backend.drop(self._stable.weights_key)
            self._stable = release
            self._baseline = trial.scores
            self._monitor = {}
            self._next_monitor = self.clock() + 86400
        else:
            kind = "rejected" if trial.gating else "rolled_back"
            details = {
                "scores": len(trial.scores),
                "quality": trial.quality,
                "extra_blocked": trial.extra_blocked,
            }
            if trial.gating:
                self.registry.reject(release.id, reason, details)
            else:
                self.registry.rollback(reason, details)
                self.metrics.rollbacks.labels(release.id, reason).inc()
            if not shared:
                self.backend.drop(release.weights_key)
            self.backend.prepare(self._stable)
            self._gate_interruption(trial)
            if not trial.gating:
                rollback_s = self.clock() - start
                self.metrics.rollback_seconds.labels(release.id).observe(rollback_s)
            self.alerts.send(kind, release.id, reason, details)
        with self._condition:
            self.last_outcome = {
                "decision_at": start,
                "rollback_s": rollback_s,
                "reason": reason,
                "generate_ms": trial.generate_ms,
                "quality": trial.quality,
            }
            self._trial = None
            if self._manual:
                if reason == "manual":
                    self._manual.set_result(release.id)
                else:
                    self._manual.set_exception(
                        InvalidTransition("Candidate already resolved")
                    )
                self._manual = None
            self._condition.notify_all()

    def _live(self, job, submitted, future, release, trial):
        job.timings["queue"] = (self.clock() - submitted) * 1000
        release_id = release.id
        code = "ok"
        try:
            image, blocked = job.run(
                release, self.backend, self.classifier, self.settings, self.clock
            )
            self._classifier_failures = 0
            if blocked:
                code = "output_blocked"
                log.warning(
                    "Output blocked release=%s prompt_sha256=%s",
                    release_id,
                    hashlib.sha256(job.prompt.encode()).hexdigest(),
                )
            else:
                result = job.response(release, image, self.clock, submitted)
        except Exception as exc:  # noqa: BLE001
            # Log the type only. The message could contain the prompt.
            if job.stage == "safety":
                code = "safety_unavailable"
                self._classifier_failed(release_id)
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
        counts = self._live_counts.setdefault(release_id, [0, 0])
        counts[0] += 1
        if code == "output_blocked":
            counts[1] += 1
            if counts[1] == 1 or counts[1] % 20 == 0:
                self._alert(
                    "live_block_rate",
                    release_id,
                    {"blocked": counts[1], "total": counts[0]},
                )
        if trial and release_id == trial.release.id:
            trial.outcomes.append(code in {"generation_failed", "timeout"})
            if "generate" in job.timings:
                trial.generate_ms.append(job.timings["generate"])
            self._decide(trial)
        if code == "ok":
            future.set_result(result)
        else:
            future.set_exception(JobError(code))
