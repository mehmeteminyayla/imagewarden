# Status

Phase: build

Next step: On a CUDA host, run the GPU integration test below after syncing the locked environment.

## Tasks

- [x] 1 Skeleton and configuration (commit 4ea0017)
- [x] 2 Registry (commit 8aa2256)
- [x] 3 Decision logic (commit 655f68f)
- [x] 4 Backends, safety and quality (commit 35a32fc)
- [x] 5 Engine and API (commit df9824e)
- [x] 6 Gate, probation and rollback (commit 31858c3)
- [x] 7 CLI and calibration (commit 26a6be5)
- [ ] 8 Demo on a real GPU (runner and Dockerfile in 133e8ce, measurements pending)
- [ ] 9 README (CPU quick start verified, GPU output and results table pending)

## Environment

Checked 2026-12-29 on macOS 27.3.1 (arm64).

- Default Python 3.14.0, project Python 3.12.13 in `.venv` via uv 0.11.28.
- `nvidia-smi`: command not found. Torch 2.16.0 reported `torch.cuda.is_available() == False`.
- `df -h .`: 26 GiB available.
- PyPI (`/simple/uv/`) and Hugging Face (`/`) both returned HTTP 200 with network access enabled.
- Server reloads release definitions on promotion and rejects changes to registered content.
- Local checks passed: 165 CPU tests and Ruff. One GPU test deselected. Model imports verified offline.
- Clean local clone: the README CPU quick start passed with an offline package cache.
- SQLite 3.53.1 in WAL mode. Exactly one promotion succeeded in each of 100 two-thread races.
  Database integrity and foreign key checks passed after the races.
- Linux x86_64 dry run selected torch 2.16.0+cpu for CI. GitHub Actions has not run.

## Blocked

BLOCKED: needs GPU for real-model tests and measurements. Set API_KEY and ADMIN_KEY on a CUDA host.
- `uv sync --locked`
- `uv run pytest -m gpu -s tests/test_backends_gpu.py`
- `uv run imagewarden bootstrap klein-4step`
- `uv run imagewarden calibrate --bad klein-1step`
- `uv run imagewarden demo --out results/` after successful calibration.
- `uv run imagewarden serve` and verify the README requests. Record measured outcomes before switching to operate.
- Dockerfile and Linux lock resolution checked statically. Local Docker daemon unavailable.

## Deviations

2026-12-29: The README records expected scenarios only. Numeric identifiers and configuration values
are included for reproducibility. No measured model values, calibration or demo results are available.
Keep phase build pending GPU evidence and CI. The Docker image has not been built.

## Open questions for the owner

None.
