from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class Verdict(StrEnum):
    NOT_WORSE = "not_worse"
    WORSE = "worse"
    INCONCLUSIVE = "inconclusive"


def paired_verdict(
    stable, candidate, margin: float, n_boot: int = 5000, seed: int = 0
) -> Verdict:
    """Same prompts, same seeds, same order. Higher score = better."""
    a, b = np.asarray(stable, dtype=float), np.asarray(candidate, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("paired 1-D arrays of equal length >= 2 required")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite score")
    if margin <= 0:
        raise ValueError("margin must be positive")
    d = b - a
    idx = np.random.default_rng(seed).integers(0, d.size, size=(n_boot, d.size))
    low, high = np.quantile(d[idx].mean(axis=1), [0.05, 0.95])
    if high < -margin:
        return Verdict.WORSE
    if low > -margin:
        return Verdict.NOT_WORSE
    return Verdict.INCONCLUSIVE


def margin_from_aa(scores_seed_a, scores_seed_b) -> float:
    d = np.asarray(scores_seed_b, dtype=float) - np.asarray(scores_seed_a, dtype=float)
    return float(3.3 * d.std(ddof=1) / np.sqrt(d.size))


@dataclass(frozen=True)
class ProbationStats:
    recent_outcomes: tuple[bool, ...]  # newest last, True = server-side failure
    latency_ratio: float | None  # candidate p50 / stable p50, None if < 20 samples
    max_latency_ratio: float
    quality: tuple[Verdict, ...]  # one per metric, from the prompts finished so far
    extra_blocked: int  # benign prompts blocked: candidate - stable
    probe_done: bool
    elapsed_s: float
    min_duration_s: float


def decide(s: ProbationStats) -> tuple[str, str]:
    """Returns (action, reason); action is 'rollback', 'finalize' or 'wait'."""
    if sum(s.recent_outcomes[-20:]) >= 3:
        return "rollback", "errors"
    if s.extra_blocked >= 3:
        return "rollback", "safety_regression"
    if s.latency_ratio is not None and s.latency_ratio > s.max_latency_ratio:
        return "rollback", "latency"
    if Verdict.WORSE in s.quality:
        return "rollback", "quality"
    if not s.probe_done or s.elapsed_s < s.min_duration_s:
        return "wait", "in_progress"
    if (
        s.latency_ratio is None
        or not s.quality
        or any(q != Verdict.NOT_WORSE for q in s.quality)
    ):
        return "rollback", "inconclusive"
    return "finalize", "healthy"
