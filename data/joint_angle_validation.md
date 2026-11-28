# Mathematical Joint-Angle Validation

- Reference basis: Analytically constructed 2D landmark triplets, not clinical or human-reference measurements.
- This checks the geometry formulas only; it is not clinical angle accuracy.

| Joint / view | Samples | MAE (deg) | RMSE (deg) | Max abs error (deg) |
|---|---:|---:|---:|---:|
| left_elbow | 3 | 0 | 0 | 0 |
| left_hip | 3 | 0 | 0 | 0 |
| left_knee | 3 | 0 | 0 | 0 |
| left_shoulder_flexion_sagittal | 4 | 0 | 0 | 0 |
| left_shoulder_abduction_frontal | 4 | 0 | 0 | 0 |

Shoulder flexion uses a sagittal-plane interpretation; shoulder abduction uses the same trunk-relative geometric elevation only when the camera is frontal. Neither is clinically validated by this synthetic geometry test.
