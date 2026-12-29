"""Exercise independent rollouts under continuous single-client traffic."""

import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .engine import Engine, JobError
from .evaluation import valid_margins
from .registry import Registry

SCENARIOS = {
    "A": ("klein-1step", False, "rejected", "quality"),
    "B": ("klein-1step", True, "rolled_back", "quality"),
    "C": ("klein-12step", True, "rolled_back", "latency"),
    "D": ("klein-4step-b", False, "stable", "healthy"),
}


def metadata(settings):
    import torch

    commit = os.getenv("IMAGEWARDEN_COMMIT")
    if not commit:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    gpu = torch.cuda.get_device_properties(0)
    return {
        "commit": commit,
        "hardware": {
            "gpu": gpu.name,
            "vram_bytes": gpu.total_memory,
            "placement": settings.placement,
        },
        "versions": {
            "python": platform.python_version(),
            "cuda": torch.version.cuda,
            **{
                name: version(name)
                for name in (
                    "torch",
                    "diffusers",
                    "transformers",
                    "accelerate",
                    "pillow",
                    "numpy",
                )
            },
        },
    }


def _exercise(engine, release_id, skip_gate, golden):
    answered = failed = candidate = 0
    live = []
    # Keep one live request outstanding. Never write image responses to disk.
    future = engine.submit(golden[0]["prompt"], golden[0]["seed"])
    started = engine.clock()
    engine.promote(release_id, skip_gate)
    while True:
        try:
            result = future.result()
        except JobError as exc:
            failed += 1
            if exc.code == "safety_unavailable":
                raise RuntimeError("Classifier unavailable during demo") from exc
        else:
            answered += 1
            candidate += result.release_id == release_id
            live.append(
                {"release_id": result.release_id, "timings_ms": result.timings_ms}
            )
        if engine.wait_for_idle(timeout=0):
            break
        row = golden[(answered + failed) % len(golden)]
        future = engine.submit(row["prompt"], row["seed"])
    report = engine.last_outcome.copy()
    measurements = report["generate_ms"]
    report.update(
        release_id=release_id,
        skip_gate=skip_gate,
        outcome=engine.registry.states()[release_id],
        detection_s=report.pop("decision_at") - started,
        answered_requests=answered,
        failed_requests=failed,
        candidate_responses=candidate,
        bad_release_responses=0 if release_id == "klein-4step-b" else candidate,
        generate_p50_ms=float(np.percentile(measurements, 50))
        if measurements
        else None,
        generate_p95_ms=float(np.percentile(measurements, 95))
        if measurements
        else None,
        live=live,
    )
    return report


def scenarios(
    source,
    releases,
    golden,
    settings,
    backend,
    classifier,
    scorer,
    calibration,
    *,
    clock=time.perf_counter,
):
    env = backend.env_key()
    stable = releases["klein-4step"]
    if (
        not valid_margins(calibration, env)
        or calibration.get("stable_digest") != stable.digest
        or calibration.get("bad_digest") != releases["klein-1step"].digest
    ):
        raise ValueError("Matching, valid calibration required for the demo")
    baseline = source.scores(stable.id, env)
    if source.stable() != stable or not all(p["id"] in baseline for p in golden):
        raise ValueError("Demo needs the original stable release and all its scores")
    for name, (release_id, skip_gate, expected, reason) in SCENARIOS.items():
        with TemporaryDirectory() as directory:
            registry = Registry(Path(directory) / "demo.db")
            registry.register(stable)
            registry.register(releases[release_id])
            for score in baseline.values():
                registry.save_score(stable.id, env, score)
            registry.bootstrap(stable.id)
            engine = Engine(
                settings,
                registry,
                backend,
                classifier,
                scorer,
                golden,
                None,
                clock,
                calibration=calibration,
            )
            engine.start()
            try:
                result = _exercise(engine, release_id, skip_gate, golden)
            finally:
                engine.stop()
        result["matches_expected"] = (
            result["outcome"] == expected and result["reason"] == reason
        )
        yield name, result
