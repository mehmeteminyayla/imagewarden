# Changelog

## Unreleased

### Added

- Immutable release definitions with pinned revisions, content digests and shared weight keys.
- YAML release loading with duplicate ID detection and validated environment settings.
- Locked Python 3.12 dependencies and a CPU test workflow with Ruff and pytest.
- Transactional SQLite release registry, restart recovery and environment-specific golden scores.
- Single-worker image API with safety checks, Prometheus metrics and asynchronous alerts.
- Paired quality evaluation, gated promotion, probation and automatic rollback.
- Golden prompts, pinned release files, calibration commands and a demo runner for CUDA hosts.
- Measured calibration and rollback demo results on an NVIDIA L4.
- README comparison image and release state diagram.
