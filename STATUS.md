# Status

Phase: build

Next step: Run the Task 1 configuration tests before implementing the release loader and settings.

## Tasks

- [ ] 1 Skeleton and configuration
- [ ] 2 Registry
- [ ] 3 Decision logic
- [ ] 4 Backends, safety and quality
- [ ] 5 Engine and API
- [ ] 6 Gate, probation and rollback
- [ ] 7 CLI and calibration
- [ ] 8 Demo on a real GPU
- [ ] 9 README

## Environment

Checked 2026-12-29 on macOS 27.3.1 (arm64).

- Default Python 3.14.0, project Python 3.12.13 available via uv 0.11.28.
- `nvidia-smi`: command not found. No local CUDA device detected.
- `df -h .`: 28 GiB available.
- PyPI (`/simple/uv/`) and Hugging Face (`/`) both returned HTTP 200 with network access enabled.

## Blocked

Real-model tests, calibration and demo measurements need a CUDA host. CPU work can proceed.

## Deviations

None.

## Open questions for the owner

None.
