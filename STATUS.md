# Status

Phase: build

Next step: Write the Task 3 decision tests from Appendix A in `tests/test_decisions.py`.

## Tasks

- [x] 1 Skeleton and configuration (commit 4ea0017)
- [x] 2 Registry (`feat: transactional release registry`)
- [ ] 3 Decision logic
- [ ] 4 Backends, safety and quality
- [ ] 5 Engine and API
- [ ] 6 Gate, probation and rollback
- [ ] 7 CLI and calibration
- [ ] 8 Demo on a real GPU
- [ ] 9 README

## Environment

Checked 2026-12-29 on macOS 27.3.1 (arm64).

- Default Python 3.14.0, project Python 3.12.13 in `.venv` via uv 0.11.28.
- `nvidia-smi`: command not found. Torch 2.16.0 reported `torch.cuda.is_available() == False`.
- `df -h .`: 27 GiB available after setup.
- PyPI (`/simple/uv/`) and Hugging Face (`/`) both returned HTTP 200 with network access enabled.
- Local checks passed: 56 CPU tests including 21 registry cases, Ruff lint and formatting.
- SQLite 3.53.1 in WAL mode. Exactly one promotion succeeded in each of 100 two-thread races.
  Database integrity and foreign key checks passed after the races.
- Linux x86_64 dry run selected torch 2.16.0+cpu for CI. GitHub Actions has not run.

## Blocked

No blocker for Tasks 1–3. Real-model tests, calibration and demo measurements need a CUDA host.

## Deviations

None.

## Open questions for the owner

None.
