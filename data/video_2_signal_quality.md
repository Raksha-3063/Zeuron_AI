# Recorded-Trace Signal Quality

- Frames: 657
- Duration: 27361.00 ms
- Median frame interval: 42.00 ms
- Selected time constant: 40.00 ms

Jitter is RMS consecutive-sample change. It combines real movement and tracking noise, so it is a comparative signal-change proxy rather than isolated measurement noise. Lag is cross-correlation delay relative to raw measurements, not ground-truth delay.

## EMA sweep

| Time constant (ms) | Median sample alpha | Angle median jitter improvement (%) | Angle median lag (ms) | Landmark median jitter improvement (%) | Landmark median lag (ms) |
|---:|---:|---:|---:|---:|---:|
| 20.00 | 0.88 | 14.38 | 0.00 | 9.52 | 0.00 |
| 40.00 | 0.65 | 27.12 | 0.00 | 14.98 | 0.00 |
| 80.00 | 0.41 | 39.38 | 41.71 | 20.79 | 41.71 |
| 120.00 | 0.30 | 45.84 | 83.42 | 24.72 | 83.42 |
| 160.00 | 0.23 | 50.22 | 125.12 | 28.13 | 125.12 |

## Per-signal results at 40.0 ms

| Signal | Unit | Raw jitter RMS | EMA jitter RMS | Improvement (%) | Lag (ms) |
|---|---|---:|---:|---:|---:|
| left_ankle | degrees | 0.55 | 0.40 | 27.27 | 0.00 |
| left_hip | degrees | 1.09 | 0.92 | 15.47 | 0.00 |
| left_knee | degrees | 0.98 | 0.79 | 19.66 | 0.00 |
| right_ankle | degrees | 0.98 | 0.72 | 27.12 | 0.00 |
| right_elbow | degrees | 1.78 | 1.17 | 34.15 | 0.00 |
| right_hip | degrees | 0.60 | 0.45 | 24.65 | 0.00 |
| right_knee | degrees | 1.13 | 0.92 | 18.28 | 0.00 |
| right_shoulder | degrees | 1.08 | 0.67 | 38.36 | 0.00 |
| right_wrist | degrees | 1.12 | 0.71 | 36.30 | 0.00 |
| image_landmark_23_x | normalized_image_coordinate | 0.00 | 0.00 | 24.35 | 0.00 |
| image_landmark_23_y | normalized_image_coordinate | 0.00 | 0.00 | 13.09 | 0.00 |
| image_landmark_24_x | normalized_image_coordinate | 0.00 | 0.00 | 15.38 | 0.00 |
| image_landmark_24_y | normalized_image_coordinate | 0.00 | 0.00 | 11.74 | 41.71 |
| image_landmark_25_x | normalized_image_coordinate | 0.00 | 0.00 | 16.84 | 0.00 |
| image_landmark_25_y | normalized_image_coordinate | 0.00 | 0.00 | 20.18 | 0.00 |
| image_landmark_26_x | normalized_image_coordinate | 0.00 | 0.00 | 13.70 | 0.00 |
| image_landmark_26_y | normalized_image_coordinate | 0.00 | 0.00 | 14.59 | 0.00 |
| image_landmark_27_x | normalized_image_coordinate | 0.00 | 0.00 | 25.50 | 0.00 |
| image_landmark_27_y | normalized_image_coordinate | 0.00 | 0.00 | 29.65 | 0.00 |
| image_landmark_28_x | normalized_image_coordinate | 0.00 | 0.00 | 9.97 | 41.71 |
| image_landmark_28_y | normalized_image_coordinate | 0.00 | 0.00 | 14.16 | 0.00 |

## Manually labeled stationary/moving segments

Unavailable: annotate stationary_segments and moving_segments in a reviewed label file.

## Missing-landmark recovery

- Missing observations (key landmarks): 2684
- Dropout runs that recovered: 10
- Dropout runs still missing at clip end: 12
- Longest observed dropout: 27361.00 ms
- Median dropout-to-reappearance time: 2794.00 ms

## Limitations

- The trace contains no independently annotated static windows or angle references.
- Whole-trace jitter includes deliberate movement; do not interpret this as landmark accuracy.
- A camera angle, subject occlusion, or pose-estimation error can dominate the measured signal.
