# Status

Phase: build

Next step: Ask the owner to approve a remote repository so CI can run, then finish the open checks below.

## Tasks

- [x] 1 Skeleton and configuration (commit 4ea0017)
- [x] 2 Registry (commit 8aa2256)
- [x] 3 Decision logic (commit 655f68f)
- [x] 4 Backends, safety and quality (commit 35a32fc)
- [x] 5 Engine and API (commit df9824e)
- [x] 6 Gate, probation and rollback (commit 31858c3)
- [x] 7 CLI and calibration (commit 26a6be5)
- [x] 8 Demo on a real GPU (runner in 133e8ce, measured on 2026-12-29, Docker image not built)
- [ ] 9 README (measured results added, server requests not yet verified on a GPU)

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

GPU run, 2026-12-29: Hugging Face Job `6b33b1695a1feff199900b10`, flavor `l4x1`, commit f27c4b8, 39 minutes.

- GPU integration test passed. Peak VRAM 20,292 MiB with `PLACEMENT=gpu`.
- Bootstrap and calibration succeeded. `klein-1step`: `detail` worse, `alignment` inconclusive.
- Demo exit code 0. Scenarios A-D matched. See `results/summary.json`.
- 165 CPU tests also passed on Linux x86_64 in a separate CPU job.

## Blocked

- GitHub Actions has not run: needs a remote repository, which the owner must approve.
- Docker image not built: needs a host with a Docker daemon.
- `imagewarden serve` and the README `curl` requests not run with the real model: needs GPU.

## Deviations

2026-12-29: Phase stays `build` until the three checks above pass.
2026-12-29: Rollback time was measured only for releases that share weights. All supplied releases use one model.

## Open questions for the owner

None.
