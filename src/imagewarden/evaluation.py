"""Pair golden scores and validate the calibration used for release decisions."""

from collections.abc import Sequence
from math import isfinite
from statistics import median
from sys import float_info

from .decisions import Verdict, paired_verdict
from .registry import GoldenScore

_METRICS = ("alignment", "detail")


def quality_verdicts(
    baseline: dict[str, GoldenScore],
    measured: dict[str, GoldenScore],
    margins: dict[str, float],
) -> dict[str, Verdict]:
    return {
        metric: paired_verdict(
            [getattr(baseline[prompt_id], metric) for prompt_id in measured],
            [getattr(score, metric) for score in measured.values()],
            margins[metric],
        )
        for metric in _METRICS
    }


def latency_ratio(
    baseline: dict[str, GoldenScore], generate_ms: Sequence[float]
) -> float | None:
    if len(baseline) < 20 or len(generate_ms) < 20:
        return None
    stable_ms = median(score.generate_ms for score in baseline.values())
    if not isfinite(stable_ms) or stable_ms <= 0:
        return None
    ratio = median(generate_ms) / stable_ms
    return ratio if isfinite(ratio) and ratio >= 0 else None


def valid_margins(calibration: dict | None, env_key: str) -> dict[str, float] | None:
    if (
        not isinstance(calibration, dict)
        or calibration.get("env_key") != env_key
        or calibration.get("valid", True) is not True
    ):
        return None
    margins = calibration.get("margins")
    if not isinstance(margins, dict):
        return None
    result = {}
    for metric in _METRICS:
        value = margins.get(metric)
        if type(value) not in (int, float) or not 0 < value <= float_info.max:
            return None
        result[metric] = float(value)
    return result
