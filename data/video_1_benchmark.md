# Recorded-Video Pipeline Benchmark

- Video: `test\video_1.mp4`
- Source FPS: 29.970
- Frames completed: 387 / 387
- Unprocessed frame share: 0.00%
- Effective end-to-end throughput: 8.65 FPS
- Total benchmark wall time: 44.722 s
- Replayed squat/jump/bicep-curl/shoulder-press counts (upper-body modes show off when not selected): 3 / 0 / off / off

| Stage | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|
| biomechanics_ms | 0.672 | 1.075 | 1.495 | 0.719 |
| inference_preprocess_ms | 0.307 | 0.531 | 0.704 | 0.336 |
| mediapipe_inference_ms | 85.998 | 99.134 | 126.890 | 87.005 |
| render_ms | 6.828 | 9.287 | 13.233 | 7.141 |
| render_video_decode_ms | 0.512 | 0.817 | 1.291 | 0.603 |
| trace_write_ms | 2.724 | 3.693 | 4.756 | 2.821 |
| video_decode_ms | 0.608 | 1.049 | 1.484 | 0.736 |
| end_to_end | 98.410 | 113.166 | 143.293 | 99.652 |

- Memory sampling: Windows process working set sampled every 30 completed frames; includes Python and native MediaPipe/OpenCV resident memory
- Initial working set: 58028032 bytes
- Final working set: 140210176 bytes
- Peak sampled working set: 232153088 bytes

- Maximum in-flight pose frames: 1
- Maximum pipeline history observed: 256 / 256 frames

The application overlay's Core FPS is the reciprocal of `PipelineManager.process_frame` latency only. It excludes MediaPipe, video decoding, rendering, and trace output; use effective end-to-end throughput above for whole-pipeline speed.
