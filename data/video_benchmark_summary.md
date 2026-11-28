# Multi-Video Full-Pipeline Benchmark

- Mode: offline, unpaced file processing
- Note: Effective FPS is offline throughput and is not a real-time camera performance guarantee. Memory peak is sampled, not continuously traced. Upper-body counts show off when their detector was not enabled.

| Video | Frames | Dropped | Squats/Jumps/Curls/Presses | Takeoffs/Landings | Source FPS | Offline FPS | Inference p95 (ms) | Engine p95 (ms) | Render p95 (ms) | E2E p50/p95/p99 (ms) | Peak working set (bytes) | Max in-flight | Pipeline history |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| video_1 | 387/387 | 0 (0.00%) | 3/0/off/off | n/a/n/a | 29.970 | 8.65 | 99.134 | 1.075 | 9.287 | 98.410/113.166/143.293 | 232153088 | 1 | 256/256 |
| video_2 | 657/657 | 0 (0.00%) | 2/0/off/off | n/a/n/a | 23.976 | 9.75 | 107.026 | 1.516 | 11.754 | 98.733/124.137/157.077 | 239505408 | 1 | 256/256 |
| video_3 | 343/343 | 0 (0.00%) | 1/6/off/off | n/a/n/a | 28.913 | 8.89 | 106.419 | 1.192 | 22.129 | 99.883/135.548/202.163 | 248991744 | 1 | 256/256 |
| Video_4 | 11385/11385 | 0 (0.00%) | 8/57/off/off | 61/57 | 30.000 | 24.03 | 51.080 | 0.781 | 6.904 | 37.198/62.152/94.098 | 251580416 | 1 | 256/256 |
