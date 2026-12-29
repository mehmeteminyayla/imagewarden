# Changelog

## 0.1.0

First version.

- Releases are YAML files with a pinned model commit. Their state and history are kept in SQLite.
- New releases pass a gate and a probation period, with automatic rollback for errors, latency, quality and safety.
- Quality margins come from calibration on the GPU you run on.
- HTTP API with a bounded queue, an NSFW filter on every image, Prometheus metrics and webhook alerts.
- New weights are downloaded while the current release keeps serving.
- If the GPU worker dies, the server sends an alert and exits so it can be restarted.
- `imagewarden demo` replays the four rollout scenarios from the README.
