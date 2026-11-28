# Recorded-Video Pipeline Benchmark

- Video: `test\Video_4.mp4`
- Source FPS: 30.000
- Frames completed: 11385 / 11385
- Unprocessed frame share: 0.00%
- Effective end-to-end throughput: 24.03 FPS
- Total benchmark wall time: 473.831 s
- Replayed squat/jump/bicep-curl/shoulder-press counts (upper-body modes show off when not selected): 8 / 57 / off / off
- Replayed jump event totals: 61 takeoffs, 57 confirmed landings
- These counts are detector predictions from pose-trace replay, not ground-truth labels.

| Stage | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|
| biomechanics_ms | 0.371 | 0.781 | 1.026 | 0.443 |
| inference_preprocess_ms | 0.187 | 0.333 | 0.449 | 0.206 |
| mediapipe_inference_ms | 29.703 | 51.080 | 81.106 | 33.246 |
| render_ms | 4.785 | 6.904 | 8.022 | 4.915 |
| render_video_decode_ms | 0.403 | 0.625 | 0.779 | 0.429 |
| trace_write_ms | 1.372 | 2.729 | 3.167 | 1.554 |
| video_decode_ms | 0.367 | 0.640 | 0.775 | 0.414 |
| end_to_end | 37.198 | 62.152 | 94.098 | 41.394 |

- Memory sampling: Windows process working set sampled every 30 completed frames; includes Python and native MediaPipe/OpenCV resident memory
- Initial working set: 60551168 bytes
- Final working set: 162521088 bytes
- Peak sampled working set: 251580416 bytes

- Maximum in-flight pose frames: 1
- Maximum pipeline history observed: 256 / 256 frames

The application overlay's Core FPS is the reciprocal of `PipelineManager.process_frame` latency only. It excludes MediaPipe, video decoding, rendering, and trace output; use effective end-to-end throughput above for whole-pipeline speed.
