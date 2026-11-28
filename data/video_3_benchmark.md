# Recorded-Video Pipeline Benchmark

- Video: `test\video_3.mp4`
- Source FPS: 28.913
- Frames completed: 343 / 343
- Unprocessed frame share: 0.00%
- Effective end-to-end throughput: 8.89 FPS
- Total benchmark wall time: 38.602 s
- Replayed squat/jump/bicep-curl/shoulder-press counts (upper-body modes show off when not selected): 1 / 6 / off / off

| Stage | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|
| biomechanics_ms | 0.603 | 1.192 | 2.808 | 0.682 |
| inference_preprocess_ms | 0.445 | 0.779 | 1.992 | 0.503 |
| mediapipe_inference_ms | 78.848 | 106.419 | 148.736 | 75.416 |
| render_ms | 14.189 | 22.129 | 32.058 | 14.608 |
| render_video_decode_ms | 0.645 | 1.205 | 1.459 | 0.788 |
| trace_write_ms | 2.465 | 4.243 | 6.628 | 2.581 |
| video_decode_ms | 0.743 | 1.496 | 3.004 | 0.906 |
| end_to_end | 99.883 | 135.548 | 202.163 | 95.764 |

- Memory sampling: Windows process working set sampled every 30 completed frames; includes Python and native MediaPipe/OpenCV resident memory
- Initial working set: 58105856 bytes
- Final working set: 145907712 bytes
- Peak sampled working set: 248991744 bytes

- Maximum in-flight pose frames: 1
- Maximum pipeline history observed: 256 / 256 frames

The application overlay's Core FPS is the reciprocal of `PipelineManager.process_frame` latency only. It excludes MediaPipe, video decoding, rendering, and trace output; use effective end-to-end throughput above for whole-pipeline speed.
