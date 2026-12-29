from prometheus_client.parser import text_string_to_metric_families

from imagewarden.metrics import Metrics


def test_metrics_export_and_registry_isolation():
    metrics = Metrics()
    metrics.stage.labels("trial", "generate").observe(1.5)
    metrics.requests.labels("trial", "ok").inc()
    metrics.queue.set(3)
    metrics.quality.labels("trial", "alignment").set(0.5)
    metrics.rollbacks.labels("trial", "quality").inc()
    metrics.rollback_seconds.labels("trial").observe(0.25)

    samples = {
        sample.name: (sample.labels, sample.value)
        for family in text_string_to_metric_families(metrics.render().decode())
        for sample in family.samples
    }
    release = {"release": "trial"}
    assert samples["imagewarden_stage_seconds_sum"] == (
        release | {"stage": "generate"},
        1.5,
    )
    assert samples["imagewarden_requests_total"] == (release | {"outcome": "ok"}, 1)
    assert samples["imagewarden_queue_depth"] == ({}, 3)
    assert samples["imagewarden_quality_score"] == (
        release | {"metric": "alignment"},
        0.5,
    )
    assert samples["imagewarden_rollbacks_total"] == (
        release | {"reason": "quality"},
        1,
    )
    assert samples["imagewarden_rollback_seconds_sum"] == (release, 0.25)
    assert b"trial" not in Metrics().render()
