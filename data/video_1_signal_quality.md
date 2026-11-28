# Recorded-Trace Signal Quality

- Frames: 387
- Duration: 12880.00 ms
- Median frame interval: 33.00 ms
- Selected time constant: 40.00 ms

Jitter is RMS consecutive-sample change. It combines real movement and tracking noise, so it is a comparative signal-change proxy rather than isolated measurement noise. Lag is cross-correlation delay relative to raw measurements, not ground-truth delay.

## EMA sweep

| Time constant (ms) | Median sample alpha | Angle median jitter improvement (%) | Angle median lag (ms) | Landmark median jitter improvement (%) | Landmark median lag (ms) |
|---:|---:|---:|---:|---:|---:|
| 20.00 | 0.81 | 6.96 | 0.00 | 6.32 | 0.00 |
| 40.00 | 0.56 | 13.07 | 33.37 | 14.72 | 33.37 |
| 80.00 | 0.34 | 22.40 | 66.73 | 23.17 | 66.74 |
| 120.00 | 0.24 | 29.25 | 66.74 | 28.08 | 100.10 |
| 160.00 | 0.19 | 37.90 | 100.11 | 31.65 | 133.47 |

## Per-signal results at 40.0 ms

| Signal | Unit | Raw jitter RMS | EMA jitter RMS | Improvement (%) | Lag (ms) |
|---|---|---:|---:|---:|---:|
| left_ankle | degrees | 0.75 | 0.57 | 24.96 | 33.37 |
| left_elbow | degrees | 0.53 | 0.28 | 46.64 | 0.00 |
| left_hip | degrees | 1.58 | 1.44 | 8.83 | 33.37 |
| left_knee | degrees | 1.57 | 1.34 | 15.06 | 33.37 |
| left_shoulder | degrees | 0.89 | 0.92 | -4.24 | 33.38 |
| left_wrist | degrees | 1.14 | 1.04 | 8.77 | 0.00 |
| right_ankle | degrees | 0.75 | 0.57 | 24.15 | 33.37 |
| right_elbow | degrees | 0.68 | 0.47 | 30.63 | 0.00 |
| right_hip | degrees | 1.48 | 1.41 | 4.40 | 33.37 |
| right_knee | degrees | 1.50 | 1.33 | 11.08 | 33.37 |
| right_shoulder | degrees | 1.05 | 0.96 | 8.22 | 33.37 |
| right_wrist | degrees | 1.28 | 0.96 | 24.73 | 33.37 |
| image_landmark_23_x | normalized_image_coordinate | 0.00 | 0.00 | 6.66 | 33.37 |
| image_landmark_23_y | normalized_image_coordinate | 0.00 | 0.00 | 4.31 | 33.37 |
| image_landmark_24_x | normalized_image_coordinate | 0.00 | 0.00 | 4.63 | 33.37 |
| image_landmark_24_y | normalized_image_coordinate | 0.00 | 0.00 | 4.69 | 33.37 |
| image_landmark_25_x | normalized_image_coordinate | 0.00 | 0.00 | 9.52 | 33.37 |
| image_landmark_25_y | normalized_image_coordinate | 0.00 | 0.00 | 18.91 | 33.37 |
| image_landmark_26_x | normalized_image_coordinate | 0.00 | 0.00 | 11.57 | 33.37 |
| image_landmark_26_y | normalized_image_coordinate | 0.00 | 0.00 | 18.95 | 33.37 |
| image_landmark_27_x | normalized_image_coordinate | 0.00 | 0.00 | 21.48 | 33.37 |
| image_landmark_27_y | normalized_image_coordinate | 0.00 | 0.00 | 24.86 | 33.37 |
| image_landmark_28_x | normalized_image_coordinate | 0.00 | 0.00 | 17.87 | 33.37 |
| image_landmark_28_y | normalized_image_coordinate | 0.00 | 0.00 | 18.77 | 33.37 |

## Manually labeled stationary/moving segments

Unavailable: annotate stationary_segments and moving_segments in a reviewed label file.

## Missing-landmark recovery

- Missing observations (key landmarks): 335
- Dropout runs that recovered: 7
- Dropout runs still missing at clip end: 1
- Longest observed dropout: 2936.00 ms
- Median dropout-to-reappearance time: 1401.00 ms

## Limitations

- The trace contains no independently annotated static windows or angle references.
- Whole-trace jitter includes deliberate movement; do not interpret this as landmark accuracy.
- A camera angle, subject occlusion, or pose-estimation error can dominate the measured signal.
