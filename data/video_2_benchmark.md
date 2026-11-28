# Recorded-Video Pipeline Benchmark

- Video: `test\video_2.mp4`
- Source FPS: 23.976
- Frames completed: 657 / 657
- Unprocessed frame share: 0.00%
- Effective end-to-end throughput: 9.75 FPS
- Total benchmark wall time: 67.415 s
- Replayed squat/jump/bicep-curl/shoulder-press counts (upper-body modes show off when not selected): 2 / 0 / off / off

| Stage | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|
| biomechanics_ms | 0.607 | 1.516 | 2.950 | 0.658 |
| inference_preprocess_ms | 0.314 | 0.518 | 1.115 | 0.352 |
| mediapipe_inference_ms | 85.804 | 107.026 | 135.021 | 85.758 |
| render_ms | 7.270 | 11.754 | 17.356 | 7.692 |
| render_video_decode_ms | 0.480 | 0.750 | 0.947 | 0.553 |
| trace_write_ms | 2.465 | 4.620 | 7.633 | 2.389 |
| video_decode_ms | 0.582 | 1.430 | 2.370 | 0.755 |
| end_to_end | 98.733 | 124.137 | 157.077 | 98.421 |

- Memory sampling: Windows process working set sampled every 30 completed frames; includes Python and native MediaPipe/OpenCV resident memory
- Initial working set: 60424192 bytes
- Final working set: 152383488 bytes
- Peak sampled working set: 239505408 bytes

- Maximum in-flight pose frames: 1
- Maximum pipeline history observed: 256 / 256 frames

The application overlay's Core FPS is the reciprocal of `PipelineManager.process_frame` latency only. It excludes MediaPipe, video decoding, rendering, and trace output; use effective end-to-end throughput above for whole-pipeline speed.
