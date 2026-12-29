"""Prometheus metrics. Each engine has its own registry."""

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


class Metrics:
    def __init__(self):
        self._registry = CollectorRegistry()
        self.stage = Histogram(
            "imagewarden_stage_seconds",
            "Time spent in each request stage.",
            ["release", "stage"],
            buckets=(*Histogram.DEFAULT_BUCKETS[:-1], 15, 30, 45, 60),
            registry=self._registry,
        )
        self.requests = Counter(
            "imagewarden_requests_total",
            "Image requests by outcome.",
            ["release", "outcome"],
            registry=self._registry,
        )
        self.queue = Gauge(
            "imagewarden_queue_depth",
            "Live requests awaiting generation.",
            registry=self._registry,
        )
        self.quality = Gauge(
            "imagewarden_quality_score",
            "Latest golden-set quality score.",
            ["release", "metric"],
            registry=self._registry,
        )
        self.rollbacks = Counter(
            "imagewarden_rollbacks_total",
            "Rollbacks by reason.",
            ["release", "reason"],
            registry=self._registry,
        )
        self.rollback_seconds = Histogram(
            "imagewarden_rollback_seconds",
            "Time from rollback decision until stable is ready.",
            ["release"],
            registry=self._registry,
        )

    def render(self) -> bytes:
        return generate_latest(self._registry)
