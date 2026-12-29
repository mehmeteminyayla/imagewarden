# Status

Phase: build

Next step: Prepare the README and verify the CPU quick start from a clean clone.

## Tasks

- [x] 1 Skeleton and configuration (commit 4ea0017)
- [x] 2 Registry (commit 8aa2256)
- [x] 3 Decision logic (commit 655f68f)
- [x] 4 Backends, safety and quality (commit 35a32fc)
- [x] 5 Engine and API (commit df9824e)
- [x] 6 Gate, probation and rollback (commit 31858c3)
- [x] 7 CLI and calibration (commit 26a6be5)
- [ ] 8 Demo on a real GPU (runner and Dockerfile implemented, measurements pending)
- [ ] 9 README

## Environment

Checked 2026-12-29 on macOS 27.3.1 (arm64).

- Default Python 3.14.0, project Python 3.12.13 in `.venv` via uv 0.11.28.
- `nvidia-smi`: command not found. Torch 2.16.0 reported `torch.cuda.is_available() == False`.
- `df -h .`: 27 GiB available after setup.
- PyPI (`/simple/uv/`) and Hugging Face (`/`) both returned HTTP 200 with network access enabled.
- Two additional regression tests cover classifier outages during batch gates and failed event writes.
- Local checks passed: 164 CPU tests and Ruff. One GPU test deselected. Model imports verified offline.
- SQLite 3.53.1 in WAL mode. Exactly one promotion succeeded in each of 100 two-thread races.
  Database integrity and foreign key checks passed after the races.
- Linux x86_64 dry run selected torch 2.16.0+cpu for CI. GitHub Actions has not run.

## Blocked

BLOCKED: needs GPU for real-model tests and measurements. Set API_KEY and ADMIN_KEY on a CUDA host.
- `uv run pytest -m gpu -s tests/test_backends_gpu.py`
- `uv run imagewarden bootstrap klein-4step`
- `uv run imagewarden calibrate --bad klein-1step`

- `uv run imagewarden demo --out results/` after successful calibration.
- Dockerfile and Linux lock resolution checked statically. Local Docker daemon unavailable.

## Deviations

None.

## Open questions for the owner

None.
