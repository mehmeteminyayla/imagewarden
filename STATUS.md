# Status

Phase: build

Next step: Push the audit fixes, then repeat calibration and the demo on an NVIDIA L4 because `env_key` changed.

## Tasks

Audit fixes, 2026-12-29: worker failure, offload cleanup, score identity, stale margins, weight download,
alert flood, PNG compression and one unused helper. 173 CPU tests and Ruff pass on Linux.

- [x] 1 Skeleton and configuration (commit 4ea0017)
- [x] 2 Registry (commit 8aa2256)
- [x] 3 Decision logic (commit 655f68f)
- [x] 4 Backends, safety and quality (commit 35a32fc)
- [x] 5 Engine and API (commit df9824e)
- [x] 6 Gate, probation and rollback (commit 31858c3)
- [x] 7 CLI and calibration (commit 26a6be5)
- [x] 8 Demo on a real GPU (runner in 133e8ce, measured on 2026-12-29, Docker image not built)
- [x] 9 README (measured results added, server requests verified on an NVIDIA L4)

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
- Linux x86_64 dry run selected torch 2.16.0+cpu for CI. GitHub Actions passed on e644ab3 and 9c330ef.

GPU run, 2026-12-29: Hugging Face Job `6b33b1695a1feff199900b10`, flavor `l4x1`, commit f27c4b8, 39 minutes.

- GPU integration test passed. Peak VRAM 20,292 MiB with `PLACEMENT=gpu`.
- Bootstrap and calibration succeeded. `klein-1step`: `detail` worse, `alignment` inconclusive.
- Demo exit code 0. Scenarios A-D matched. See `results/summary.json`.
- 165 CPU tests also passed on Linux x86_64 in a separate CPU job.

Server check, 2026-12-29: Hugging Face Job `6b33bd716653ff6ce5286a6e`, flavor `l4x1`, 7 minutes, same source as f27c4b8.

- `readyz`, `releases` and `images` from the README returned 200 with the real model.
- Missing key and API key on an admin route returned 401. The server log contained no prompt text.
- `imagewarden promote klein-1step` through the enabled gate ended in `rejected` for `quality`.

## Blocked

- `calibration.json` and `results/` predate the audit fixes. The server refuses promotions with them until
  the GPU run is repeated: needs GPU.
- Offload cleanup after a timeout is tested with a fake pipeline only: needs GPU.
- Docker image not built: the owner runs the build, this session cannot reach the Docker daemon.

## Deviations

2026-12-29: Phase stays `build` until the two checks above pass.
2026-12-29: Rollback time was measured only for releases that share weights. All supplied releases use one model.

## Open questions for the owner

None.
