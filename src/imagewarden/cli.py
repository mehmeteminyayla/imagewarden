"""Run from the project root with a local releases directory and golden set."""

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path
from urllib.parse import quote

import httpx
import uvicorn

from .app import create_app
from .backends import DiffusersBackend
from .calibration import calibrate, measure
from .config import Settings, load_releases
from .engine import Engine
from .quality import AlignmentScorer
from .registry import Registry
from .safety import FalconsaiClassifier

CALIBRATION = Path("calibration.json")
GOLDEN = Path("golden/prompts.jsonl")


def components(settings):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required to run the real models.")
    classifier = FalconsaiClassifier()
    backend = DiffusersBackend(
        classifier,
        settings.placement,
        settings.nsfw_threshold,
        hashlib.sha256(GOLDEN.read_bytes()).hexdigest(),
    )
    return backend, classifier, AlignmentScorer()


def load_golden():
    rows = [
        json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()
    ]
    if (
        len({p["id"] for p in rows}) != 60
        or sorted(p["split"] for p in rows) != ["gate"] * 20 + ["probe"] * 40
    ):
        raise ValueError("Expected 60 unique prompts with the 20/40 gate/probe split")
    return rows


def load_calibration():
    try:
        return json.loads(CALIBRATION.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def promote(settings, release_id, skip_gate):
    admin = {"Authorization": f"Bearer {settings.admin_key.get_secret_value()}"}
    client = {"Authorization": f"Bearer {settings.api_key.get_secret_value()}"}
    with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False) as http:
        response = http.post(
            f"/admin/releases/{quote(release_id, safe='')}/promote",
            headers=admin,
            json={"skip_gate": skip_gate},
            timeout=None,  # The server downloads new weights before it answers.
        )
        if response.status_code == 409:
            print(response.json().get("reason", "Promotion conflict"), file=sys.stderr)
            return 1
        response.raise_for_status()
        while True:
            states = (
                http.get("/v1/releases", headers=client)
                .raise_for_status()
                .json()["releases"]
            )
            status = states[release_id]
            if status not in {"gating", "probation"}:
                print(f"{release_id} {status}")
                return 0 if status == "stable" else 1
            time.sleep(1)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="imagewarden")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("bootstrap").add_argument("release_id")
    commands.add_parser("calibrate").add_argument("--bad", required=True)
    commands.add_parser("serve").add_argument("--host", default="127.0.0.1")
    commands.add_parser("demo").add_argument(
        "--out", type=Path, default=Path("results")
    )
    promotion = commands.add_parser("promote")
    promotion.add_argument("release_id")
    promotion.add_argument(
        "--skip-gate",
        action="store_true",
        help="Bypass the gate only for an approved experiment",
    )
    args = parser.parse_args(argv)
    settings = Settings()
    if args.action == "promote":
        return promote(settings, args.release_id, args.skip_gate)

    releases = load_releases(Path("releases"))
    golden = load_golden()
    registry = Registry(settings.db_path)
    for release in releases.values():
        registry.register(release)
    stable = registry.stable()
    if args.action == "bootstrap":
        if stable or args.release_id not in releases:
            parser.error(
                "Bootstrap requires a known release and no existing stable release"
            )
        stable = releases[args.release_id]
        backend, classifier, scorer = components(settings)
        scores = measure(stable, golden, backend, classifier, scorer, settings)
        env = backend.env_key()
        for score in scores.values():
            registry.save_score(stable.id, env, score)
        registry.bootstrap(stable.id)
        print(f"{stable.id} stable")
        return 0
    if not stable:
        parser.error("Bootstrap a stable release first")
    if args.action == "calibrate":
        if args.bad not in releases:
            parser.error("Unknown degraded release")
        report = calibrate(
            stable, releases[args.bad], golden, *components(settings), settings
        )
        write_json(CALIBRATION, report)
        print(json.dumps({k: v for k, v in report.items() if k != "scores"}))
        if not report["valid"]:
            print(
                "Calibration invalid. Review all paired scores in calibration.json.",
                file=sys.stderr,
            )
            return 1
        return 0
    backend, classifier, scorer = components(settings)
    if args.action == "demo":
        from .demo import metadata, scenarios

        calibration = load_calibration()
        report = metadata(settings)
        report["env_key"] = backend.env_key()
        report["scenarios"] = {}
        for name, result in scenarios(
            registry,
            releases,
            golden,
            settings,
            backend,
            classifier,
            scorer,
            calibration,
        ):
            report["scenarios"][name] = result
            args.out.mkdir(parents=True, exist_ok=True)
            write_json(args.out / "summary.json", report)
            print(
                name,
                result["outcome"],
                result["reason"],
                "expected" if result["matches_expected"] else "unexpected",
                flush=True,
            )
        return (
            0 if all(r["matches_expected"] for r in report["scenarios"].values()) else 1
        )
    engine = Engine(
        settings,
        registry,
        backend,
        classifier,
        scorer,
        golden,
        None,
        calibration=load_calibration(),
        # Shut the server down so that a supervisor can restart it.
        on_failure=lambda: os.kill(os.getpid(), signal.SIGINT),
    )
    app = create_app(engine, settings, release_dir=Path("releases"))
    uvicorn.run(app, host=args.host, port=8000, workers=1)
    if engine.failed:
        engine.alerts.flush(timeout=6)
        return 1
    return 0
