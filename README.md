# imagewarden

imagewarden evaluates text-to-image releases before they receive traffic and can restore the trusted release automatically during probation. If you only need an HTTP queue, cancellation and event streaming, use [`diffusers serve`](https://github.com/huggingface/diffusers/tree/v0.44.0/src/diffusers/commands/serve). imagewarden adds an output classifier, Prometheus metrics, a quality gate and automatic rollback to the serving workflow supported by the pinned Diffusers version.

**Scenario B** sends traffic to a deliberately degraded release that skips the gate in an isolated demo. The expected outcome is a rollback for quality. Real GPU output is pending.

## Quick start

Run commands from a clean checkout with [uv](https://docs.astral.sh/uv/) installed. The project selects Python 3.12. The first sync needs package access. The default test suite uses synthetic images and requires no model weights.

```sh
uv sync --locked --extra cpu
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q
uv run --no-sync imagewarden --help
```

### Run on a CUDA host

Use a Linux NVIDIA host with a compatible driver, sufficient RAM and disk for the models. Set distinct, private `API_KEY` and `ADMIN_KEY` environment variables. Keep them out of source control. Set `PLACEMENT=offload` for CPU offload if needed. Leave the server stopped while bootstrapping, calibrating or running the demo.

```sh
set -e
uv sync --locked
uv run --no-sync pytest -m gpu -s tests/test_backends_gpu.py
uv run --no-sync imagewarden bootstrap klein-4step
uv run --no-sync imagewarden calibrate --bad klein-1step
uv run --no-sync imagewarden demo --out results/
uv run --no-sync imagewarden serve
```

Bootstrap runs once per database. It measures the stable release and saves scores in SQLite. If calibration exits unsuccessfully, inspect `calibration.json` before continuing. The server can still serve stable with missing, invalid or environment-mismatched calibration. It refuses promotions until calibration and stable scores are available.

From a separate shell with the same keys, check the active release and request a PNG as base64.

```sh
api=http://127.0.0.1:8000
curl -fsS "$api/readyz"
curl -fsS -H "Authorization: Bearer $API_KEY" "$api/v1/releases"
curl -fsS -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
  -d '{"prompt":"A green pear on a white plate"}' "$api/v1/images"
```

For a new release, copy a [release definition](releases/klein-4step.yaml), assign a fresh ID and pin the model commit. Run `uv run --no-sync imagewarden promote <id>` and wait for the outcome. Keep the gate enabled. The server reads the release directory on promotion and rejects edits to registered IDs. Inspect `GET /admin/events` or call `POST /admin/rollback` with the admin bearer key. The latter rejects a gated candidate or ends probation. Health, readiness and Prometheus metrics are unauthenticated.

### Docker

Build on the CUDA host. Use fresh named volumes for writable runtime state and the Hugging Face cache. The image runs as a non-root user and contains no model weights.

```sh
docker build --build-arg IMAGEWARDEN_COMMIT="$(git rev-parse HEAD)" -t imagewarden .
run_imagewarden() {
  docker run --rm --gpus all -e API_KEY -e ADMIN_KEY -e PLACEMENT \
    -v imagewarden-models:/models -v imagewarden-data:/workspace \
    -p 127.0.0.1:8000:8000 imagewarden "$@"
}
run_imagewarden bootstrap klein-4step
run_imagewarden calibrate --bad klein-1step
run_imagewarden demo --out results/
run_imagewarden
```

Use the same volumes for each invocation. The container stores the database, calibration and results under `/workspace`. The published port is restricted to host loopback.

## Results

There are no real GPU measurements yet. Each scenario uses a fresh temporary registry seeded from stable, with continuous live requests. The demo records observed outcomes, timing samples, hardware, package versions and commit in `results/summary.json`. A mismatch is saved and produces a nonzero exit.

| Scenario | Candidate | Gate | Expected | Measured |
| --- | --- | --- | --- | --- |
| A | `klein-1step` | Enabled | Rejected for quality | Pending |
| B | `klein-1step` | Skipped | Rolled back for quality | Pending |
| C | `klein-12step` | Skipped | Rolled back for latency | Pending |
| D | `klein-4step-b` | Enabled | Stable | Pending |

Scenario D repeats the baseline settings under a new ID to check for false alarms. The failing-release case is covered by CPU tests. The supplied scenarios share weights. The duration of a gate with different weights remains unmeasured on real hardware.

## Rollback rules

The gate checks a subset of the [golden set](golden/prompts.jsonl) while stable serves live traffic. A candidate that passes receives all live traffic during probation. Each waiting job selects its release at dequeue. When weights differ the worker runs the gate as a batch, delays queued requests, rejects overflow and records the interruption in a `gate_interruption` event.

- Repeated server failures, extra blocked benign prompts, a high median generation-time ratio or worse quality stop evaluation. See [the decision policy](src/imagewarden/decisions.py) for the exact thresholds. Queue time is excluded.
- Probation requires both the full set of scores and the minimum duration. An inconclusive result at that point rolls back.
- A restart during gate or probation rolls back the candidate. Rejected and rolled-back IDs are final. A retired release may be promoted again.
- Live safety blocks and classifier errors trigger alerts and are excluded from the failure count. Set `ALERT_WEBHOOK_URL` for best-effort asynchronous delivery.

## Statistics and calibration

Stable and candidate use the same prompts and seeds. A paired bootstrap compares mean changes in SigLIP alignment and log Laplacian variance. The latter responds to blur but can also reward noise. Neither signal assesses anatomy reliably. Generation latency uses the median for decisions and reports the upper percentile for inspection.

Calibration repeats stable with different seeds and derives each margin from the standard error of paired differences. The deliberately degraded release must score worse on at least one signal. Inspect the saved distributions if this check fails. Never adjust margins to force a pass.

Scores are keyed by GPU name, Torch version and Diffusers version. The service rechecks stable at startup and daily. This can reveal driver, library or hardware changes. A stable regression raises an alert because there is no verified fallback after promotion.

## Safety limits

The classifier makes a binary NSFW decision. A blocked output or a classifier failure returns no image. The service never persists blocked images. It logs a prompt digest for blocked live requests. Calibration records the **false positive rate on 60 benign prompts** for each run. Recall has not been measured.

This classifier is not designed for violence, hate, impersonation of real people or child sexual abuse material. The service has no input moderation and is unsuitable for public exposure. Read the [generator model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) about filtering inputs and outputs and its out-of-scope uses.

## Known limits

Run one process with one GPU worker. Different-weight rollbacks require enough host memory to keep stable available. Offload changes latency, so calibrate and evaluate with consistent placement. The in-memory request queue does not survive a process restart.

## Not included

Kubernetes, multiple GPUs, percentage traffic splitting, web UI, image-to-image, LoRA, Redis, Celery, user accounts, billing and Grafana.

## Model licences

The model cards list Apache-2.0 for [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [Falconsai NSFW detection](https://huggingface.co/Falconsai/nsfw_image_detection) and [SigLIP2 base](https://huggingface.co/google/siglip2-base-patch16-224). Project code uses the [Apache licence](LICENSE). The [original golden prompts](golden/LICENSE.md) are dedicated to the public domain under CC0.
