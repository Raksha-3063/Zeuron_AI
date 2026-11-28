# Recorded-Trace Signal Quality

- Frames: 343
- Duration: 11829.00 ms
- Median frame interval: 35.00 ms
- Selected time constant: 40.00 ms

Jitter is RMS consecutive-sample change. It combines real movement and tracking noise, so it is a comparative signal-change proxy rather than isolated measurement noise. Lag is cross-correlation delay relative to raw measurements, not ground-truth delay.

## EMA sweep

| Time constant (ms) | Median sample alpha | Angle median jitter improvement (%) | Angle median lag (ms) | Landmark median jitter improvement (%) | Landmark median lag (ms) |
|---:|---:|---:|---:|---:|---:|
| 20.00 | 0.83 | 19.63 | 0.00 | 4.77 | 0.00 |
| 40.00 | 0.58 | 40.75 | 0.00 | 11.60 | 34.59 |
| 80.00 | 0.35 | 49.75 | 34.59 | 22.29 | 69.17 |
| 120.00 | 0.25 | 57.32 | 51.89 | 31.28 | 69.17 |
| 160.00 | 0.20 | 62.94 | 69.19 | 38.65 | 103.76 |

## Per-signal results at 40.0 ms

| Signal | Unit | Raw jitter RMS | EMA jitter RMS | Improvement (%) | Lag (ms) |
|---|---|---:|---:|---:|---:|
| left_ankle | degrees | 3.40 | 1.86 | 45.37 | 0.00 |
| left_elbow | degrees | 4.31 | 0.76 | 82.44 | 0.00 |
| left_hip | degrees | 8.65 | 7.11 | 17.79 | 34.59 |
| left_knee | degrees | 7.11 | 5.76 | 19.00 | 0.00 |
| left_shoulder | degrees | 3.01 | 1.83 | 39.31 | 34.60 |
| left_wrist | degrees | 5.33 | 1.01 | 81.07 | 0.00 |
| right_ankle | degrees | 4.15 | 2.40 | 42.19 | 0.00 |
| right_elbow | degrees | 13.07 | 7.22 | 44.79 | 0.00 |
| right_hip | degrees | 7.71 | 6.94 | 9.89 | 34.59 |
| right_knee | degrees | 8.10 | 6.45 | 20.30 | 34.59 |
| right_shoulder | degrees | 12.83 | 9.64 | 24.92 | 34.59 |
| right_wrist | degrees | 19.64 | 10.29 | 47.62 | 0.00 |
| image_landmark_23_x | normalized_image_coordinate | 0.00 | 0.00 | 15.02 | 34.59 |
| image_landmark_23_y | normalized_image_coordinate | 0.02 | 0.01 | 6.09 | 34.59 |
| image_landmark_24_x | normalized_image_coordinate | 0.00 | 0.00 | 10.80 | 34.59 |
| image_landmark_24_y | normalized_image_coordinate | 0.02 | 0.01 | 6.24 | 34.59 |
| image_landmark_25_x | normalized_image_coordinate | 0.00 | 0.00 | 18.81 | 34.59 |
| image_landmark_25_y | normalized_image_coordinate | 0.01 | 0.01 | 9.32 | 34.59 |
| image_landmark_26_x | normalized_image_coordinate | 0.00 | 0.00 | 14.56 | 34.59 |
| image_landmark_26_y | normalized_image_coordinate | 0.01 | 0.01 | 10.40 | 34.59 |
| image_landmark_27_x | normalized_image_coordinate | 0.01 | 0.00 | 32.60 | 0.00 |
| image_landmark_27_y | normalized_image_coordinate | 0.01 | 0.01 | 11.65 | 34.59 |
| image_landmark_28_x | normalized_image_coordinate | 0.00 | 0.00 | 29.68 | 0.00 |
| image_landmark_28_y | normalized_image_coordinate | 0.01 | 0.01 | 11.54 | 34.59 |

## Manually labeled stationary/moving segments

Unavailable: annotate stationary_segments and moving_segments in a reviewed label file.

## Missing-landmark recovery

- Missing observations (key landmarks): 726
- Dropout runs that recovered: 17
- Dropout runs still missing at clip end: 0
- Longest observed dropout: 5188.00 ms
- Median dropout-to-reappearance time: 657.00 ms

## Limitations

- The trace contains no independently annotated static windows or angle references.
- Whole-trace jitter includes deliberate movement; do not interpret this as landmark accuracy.
- A camera angle, subject occlusion, or pose-estimation error can dominate the measured signal.
