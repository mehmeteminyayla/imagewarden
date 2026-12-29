"""Score a release on the golden set, and work out the quality margins."""

import time
from dataclasses import asdict
from math import isfinite

from .decisions import Verdict, margin_from_aa
from .engine import Generation
from .evaluation import quality_verdicts
from .registry import GoldenScore


def measure(
    release,
    golden,
    backend,
    classifier,
    scorer,
    settings,
    *,
    offset=0,
    clock=time.perf_counter,
) -> dict[str, GoldenScore]:
    backend.prepare(release)
    scores = {}
    for row in golden:
        job = Generation(row["prompt"], row["seed"] + offset)
        image, blocked = job.run(release, backend, classifier, settings, clock)
        scores[row["id"]] = job.score(row["id"], image, blocked, scorer)
    return scores


def calibrate(
    stable,
    bad,
    golden,
    backend,
    classifier,
    scorer,
    settings,
    *,
    clock=time.perf_counter,
) -> dict:
    inputs = (golden, backend, classifier, scorer, settings)
    a = measure(stable, *inputs, clock=clock)
    b = measure(stable, *inputs, offset=100000, clock=clock)
    degraded = measure(bad, *inputs, clock=clock)
    runs = {"a": a, "b": b, "bad": degraded}
    margins = {
        metric: margin_from_aa(
            [getattr(a[key], metric) for key in a],
            [getattr(b[key], metric) for key in a],
        )
        for metric in ("alignment", "detail")
    }
    verdicts = {}
    if all(isfinite(value) and value > 0 for value in margins.values()):
        verdicts = quality_verdicts(a, degraded, margins)
    return {
        "valid": Verdict.WORSE in verdicts.values(),
        "env_key": backend.env_key(),
        "stable_digest": stable.digest,
        "bad_digest": bad.digest,
        "margins": margins,
        "bad_verdicts": verdicts,
        "scores": {
            name: {key: asdict(score) for key, score in scores.items()}
            for name, scores in runs.items()
        },
        "false_positive_rate": {
            name: sum(score.blocked for score in scores.values()) / len(scores)
            for name, scores in runs.items()
        },
    }
