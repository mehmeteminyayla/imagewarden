from dataclasses import replace

import pytest

from imagewarden.decisions import (
    ProbationStats,
    Verdict,
    decide,
    margin_from_aa,
    paired_verdict,
)

BASE = ProbationStats(
    recent_outcomes=(False,) * 40,
    latency_ratio=1.0,
    max_latency_ratio=1.25,
    quality=(Verdict.NOT_WORSE,) * 2,
    extra_blocked=0,
    probe_done=True,
    elapsed_s=700,
    min_duration_s=600,
)


@pytest.mark.parametrize(
    ("changes", "action", "reason"),
    [
        ({}, "finalize", "healthy"),
        ({"recent_outcomes": (False,) * 37 + (True,) * 3}, "rollback", "errors"),
        ({"recent_outcomes": (True,) * 3 + (False,) * 20}, "finalize", "healthy"),
        ({"latency_ratio": 1.26}, "rollback", "latency"),
        ({"latency_ratio": 1.25}, "finalize", "healthy"),
        ({"latency_ratio": None}, "rollback", "inconclusive"),
        ({"extra_blocked": 3}, "rollback", "safety_regression"),
        (
            {"quality": (Verdict.WORSE, Verdict.NOT_WORSE), "probe_done": False},
            "rollback",
            "quality",
        ),
        ({"quality": (Verdict.INCONCLUSIVE,) * 2}, "rollback", "inconclusive"),
        ({"quality": ()}, "rollback", "inconclusive"),
        ({"elapsed_s": 599}, "wait", "in_progress"),
        ({"elapsed_s": 600}, "finalize", "healthy"),
        ({"probe_done": False}, "wait", "in_progress"),
    ],
)
def test_decide(changes, action, reason):
    assert decide(replace(BASE, **changes)) == (action, reason)


@pytest.mark.parametrize(
    ("left", "right", "margin"),
    [
        ([1, 2], [1, 2, 3], 1),
        ([1, float("nan")], [1, 2], 1),
        ([1], [1], 1),
        ([1, 2], [1, 2], 0),
        ([1, 2], [1, 2], -1),
        ([[1], [2]], [[1], [2]], 1),
    ],
)
def test_reject_invalid_pairs(left, right, margin):
    with pytest.raises(ValueError):
        paired_verdict(left, right, margin)


@pytest.mark.parametrize(
    ("delta", "verdict"),
    [
        (0, Verdict.NOT_WORSE),
        (-1, Verdict.INCONCLUSIVE),
        (-2, Verdict.WORSE),
    ],
)
def test_margin_boundary(delta, verdict):
    assert paired_verdict([3, 4], [3 + delta, 4 + delta], 1) == verdict


def test_margin_uses_paired_sample_standard_error():
    assert margin_from_aa([2, 4], [2, 6]) == pytest.approx(3.3)
