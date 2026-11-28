# Design and Evaluation

## Implemented pipeline

The application remains a local streaming pipeline: OpenCV frames go through
MediaPipe `PoseLandmarker` in `VIDEO` mode, become `PoseFrame` records, and are
processed by `PipelineManager`. The optional C++ core was not changed; the
Python path is the validated implementation.

```mermaid
flowchart LR
    V[OpenCV video frame] --> A[MediaPipe video adapter]
    A --> P[PoseFrame]
    P --> PP[Pose validation and joint mapping]
    PP --> S[Timestamp-aware EMA]
    S --> AC[Joint angle and kinematic calculations]
    AC --> R[ROM accumulator]
    AC --> SA[SquatAnalyzer]
    PP --> JA[JumpAnalyzer]
    JA --> SA
    R --> O[PipelineOutput]
    SA --> O
    JA --> O
    O --> D[OpenCV renderer and JSONL output]
```

`PipelineManager` owns the stateful filters and analyzers. The older
single-signal `RepJumpDetector` in `biomechanics/rep_jump_detector.py` is not
used by the pipeline; the active squat and jump analytics are separate so
bilateral jump tracking is not coupled to knee-angle availability.

## Defects addressed

| Defect and root cause | Fix | Regression evidence |
|---|---|---|
| Empty/short/low-confidence detections could raise while indexing landmarks, or let non-finite points into geometry. | Map only complete, finite, visible/present joints; emit a tracking-lost output when hips are unavailable; retain counts but expose no stale current angles. | `test_pose_processing_accepts_empty_partial_and_low_confidence_poses`, `test_pipeline_handles_tracking_loss_and_recovers`. |
| A partially populated world pose could silently switch some calculations to normalized image coordinates. | `auto` selects world coordinates whenever world data is supplied; missing world triplets are omitted. Image-space calculation is used only when world data is absent or explicitly requested. | `test_world_angles_are_preferred_without_per_joint_image_fallback`. |
| Non-positive `dt` was returned as a plausible zero velocity, and long tracking gaps could create jump events. | Kinematic helpers return `NaN` for invalid intervals; the pipeline rejects non-monotonic timestamps; the jump analyzer resets an incomplete event after a gap over 250 ms. | `test_kinematic_derivatives_use_seconds_and_jump_height_milliseconds`, `test_jump_duplicate_timestamp_and_long_gap_do_not_complete_jump`, `test_pipeline_rejects_non_monotonic_timestamps`. |
| A positive ankle/hip vertical velocity alone could mark mid-air descent as landing. | Landing additionally requires both ankles to return within 0.06 normalized image units of their grounded references. | In `video_3_session.jsonl`, ankles are about `0.70/0.71` at 2490 ms while the previous grounded samples are about `0.88/0.89`; no landing is emitted then. Landing is emitted later, after the ankles return near the reference. `test_downward_motion_away_from_ground_is_not_landing` covers the failure mode. |
| Capture cleanup was not protected for all inference exceptions. | OpenCV capture release is in `finally`; MediaPipe's context manager closes the landmarker. Video dimensions/FPS and file paths are checked. | The full local video inference command completed and wrote all trace records. |

## Coordinate conventions and formulas

- **Joint angles:** three-point included angle is
  `acos(clamp((BA · BC) / (|BA| |BC|), -1, 1))` in degrees. Zero-length or
  non-finite vectors yield `NaN` and are excluded. Elbow, wrist, hip, and knee
  flexion proxies use `180° - included_angle`; a straight limb is near `0°`.
  These are geometric proxies, not clinically validated goniometry.
- **Coordinate selection:** MediaPipe world landmarks are 3D metres. When
  supplied, the engine uses them for angles and does not substitute image
  coordinates for an incomplete world triplet. Normalized image landmarks
  (`x,y`) are used only when world landmarks are absent; before 2D geometry,
  x is scaled by image width and y by image height.
- **Jump vertical motion:** the detector uses normalized image-space `y`, which
  increases downward. Therefore negative `dy/dt` is upward and positive `dy/dt`
  is downward. Both ankles and the hip center must move coherently at takeoff;
  landing requires coherent downward movement plus return near each grounded
  ankle-height reference.
- **Derivatives:** `velocity = Δvalue / Δt_seconds`; angle velocity is
  degrees/second. Image-space vertical velocity is normalized-coordinate units
  per second, not metres/second.
- **Jump height:** `h = gT²/8`, with `g=9.81 m/s²`, assumes symmetric ballistic
  flight and equal takeoff/landing heights. `v_takeoff = gT/2` is likewise an
  estimate, not a direct measurement.
- **Smoothing:** timestamp-aware EMA uses
  `alpha = 1 - exp(-Δt / τ)`. The default pipeline setting corresponds to an
  evidence-selected 40 ms time constant. Non-finite samples hold the last
  valid value; reset and tracking loss clear filter continuity. Explicit
  legacy `smoothing_window=5` selects 80 ms for callers relying on the prior
  option.

## Active state machines

Squat phases are exposed as `standing`, `descending`, `bottom`, and `ascending`.
Only a completed return to the configured standing flexion threshold counts.
Tracking loss cancels an incomplete rep. A jump takes priority in the
orchestration: squat updates pause during takeoff/airborne/landing, and squat
reps overlapping a confirmed jump or its 600 ms preparation interval are
removed.

```mermaid
stateDiagram-v2
    [*] --> STANDING
    STANDING --> DESCENDING: hip and knee flexion reach start threshold
    DESCENDING --> DESCENDING: flexion continues increasing
    DESCENDING --> BOTTOM: no new peak / flexion plateaus
    BOTTOM --> DESCENDING: a deeper peak is reached
    BOTTOM --> ASCENDING: both joints fall at least bottom_tolerance below peak
    DESCENDING --> ASCENDING: both joints fall at least bottom_tolerance below peak
    ASCENDING --> STANDING: both joints reach return_flexion threshold / count one rep
    DESCENDING --> STANDING: tracking loss / cancel incomplete rep
    BOTTOM --> STANDING: tracking loss / cancel incomplete rep
    ASCENDING --> STANDING: tracking loss / cancel incomplete rep
```

Jump state is separately `grounded -> takeoff -> airborne -> landing`. A
takeoff requires both ankle velocities and hip-center velocity at or below
`-0.1 normalized units/s`; a landing requires all three at or above
`+0.1 normalized units/s`, both ankles near their ground references, and at
least 100 ms flight time. A 250 ms post-landing cooldown prevents immediate
retriggering. A gap over 250 ms or invalid landmarks cancels an unconfirmed
jump. This remains a 2D pose estimate and can fail with camera motion, foot
occlusion, or significant changes in stance position.

```mermaid
stateDiagram-v2
    [*] --> GROUNDED
    GROUNDED --> TAKEOFF: both ankle and hip velocities <= -takeoff_threshold; cooldown elapsed
    TAKEOFF --> AIRBORNE: latch takeoff timestamp and emit takeoff event
    AIRBORNE --> LANDING: all three velocities >= landing_threshold and both ankles near ground reference
    LANDING --> GROUNDED: flight >= minimum; count once and start cooldown
    LANDING --> GROUNDED: flight < minimum; do not count and start cooldown
    AIRBORNE --> GROUNDED: invalid pose or frame gap > maximum; cancel incomplete jump
    GROUNDED --> GROUNDED: takeoff guard fails or cooldown active
```

The renderer presents joint angle rows in a left-side table and activity,
counts, vertical velocity, and processing metrics in a right-side table. It
renders at 2x source dimensions with compact high-contrast type. The matching
`benchmarks.summarize_videos` command replays all three saved traces and
exports equivalent per-video measurements as CSV, JSON, and a Markdown table.

## Reproducible evaluation

Run the complete local application pipeline (from the repository root):

```powershell
.\.venv\Scripts\python.exe -m adapters.mediapipe_video_runner `
  --video test\video_3.mp4 `
  --model models\pose_landmarker_full.task `
  --out data\video_3_session.jsonl `
  --render test\video_3_measured.mp4
```

For a stage-by-stage performance run on the source video:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.video_benchmark `
  --video test\video_3.mp4 `
  --model models\pose_landmarker_full.task `
  --trace data\video_3_benchmark.jsonl `
  --render test\video_3_benchmark.mp4 `
  --report data\video_3_benchmark.json
```

The latest all-video run on this Windows machine completed every source frame
with no unprocessed frames. Results are offline/unpaced, and performance
varies by run and machine:

| Video | Source FPS | Frames | Offline FPS | Inference p50/p95/p99 (ms) | Engine p95 (ms) | Render p95 (ms) | End-to-end p50/p95/p99 (ms) | Peak working set (MB) |
|---|---:|---:|---:|---|---:|---:|---|---:|
| video_1 | 29.970 | 387/387 | 8.65 | 85.998/99.134/126.890 | 1.075 | 9.287 | 98.410/113.166/143.293 | 232.2 |
| video_2 | 23.976 | 657/657 | 9.75 | 85.804/107.027/135.021 | 1.517 | 11.754 | 98.733/124.137/157.077 | 239.5 |
| video_3 | 28.913 | 343/343 | 8.89 | 78.848/106.419/148.736 | 1.192 | 22.129 | 99.883/135.548/202.163 | 249.0 |

Detected counts on this run were **3/0**, **2/0**, and **1/6** squats/jumps
respectively. Upper-body modes were not enabled and are reported as "off", not
as measured zero counts. The full per-video stage breakdowns and buffering
measurements are in
[`data/video_benchmark_summary.md`](./data/video_benchmark_summary.md) and
[`data/video_3_benchmark.md`](./data/video_3_benchmark.md). These are not
real-time camera guarantees; the measured offline throughput was below each
source's nominal FPS.

The earlier visualization's 3,000–4,000 FPS came from the reciprocal of
`PipelineManager.process_frame` latency. It excludes MediaPipe, decoding,
rendering and trace output. The overlay label is now **Core FPS** to state
that scope; the benchmark's effective pipeline FPS and end-to-end percentiles
are the whole application measurements.

The trace previously lost the candidate takeoff at frame **187 / 6468 ms**
because an ankle observation was missing during flight. The subject's source
video shows the takeoff; the next valid ground-return occurs at frame
**203 / 7021 ms**. The detector now bridges tracking loss only within its
250 ms valid-frame gap and counts only after this return is confirmed. It
reports six completed landing events, not six inferred ground-truth labels.

The recorded-trace EMA sweep compared 20/40/80/120/160 ms constants. The
selected **40 ms** setting has median per-step angle change improvement
**40.75%** and median image-landmark improvement **11.60%**, with median
raw-relative correlation lag of **0 ms for angles and 34.59 ms for
landmarks**. For the left/right knee specifically, measured change RMS was
**7.11°→5.76° (19.0%)** and **8.10°→6.45° (20.3%)**. At 80 ms, knee jitter
reduction rises to roughly 35% but the estimated angle lag rises to one frame
(about 35 ms). These measures combine movement and tracking noise; they are
not ground-truth measurement error. See
[`data/video_3_signal_quality.md`](./data/video_3_signal_quality.md).

Upper-body repetition detectors are opt-in through `--exercise bicep_curl`
and/or `--exercise shoulder_press`; they default off to avoid interpreting
unrelated arm motion as reps. The annotation files remain unreviewed, so event
detection accuracy for all four videos is unavailable; see each
`data/video_*_accuracy.md` report. The mathematical angle report uses
constructed geometry only and is not clinical validation.

No independent labels have been completed for any of the four clips.
Per-video unreviewed templates and scoring reports are provided; all four
accuracy reports correctly state **unavailable** until an annotator completes
review and marks the label file reviewed. See
[`docs/input-schema.md`](./docs/input-schema.md). The new frame-based evaluator
reports squat and jump-repetition precision/recall/F1, jump takeoff/landing
metrics, FP/FN, signed detection delay, and joint-angle MAE/RMSE/maximum error.
Never reuse detector predictions as labels.

Mathematical 2D reference geometries independently verify knee, hip, elbow,
shoulder flexion, and frontal-view shoulder abduction. Their zero-error result
only checks geometry on constructed points; it is not clinical measurement
accuracy. See [`data/joint_angle_validation.md`](./data/joint_angle_validation.md).

## Tests and limitations

`.\.venv\Scripts\python.exe -m pytest -q` runs the unit, edge,
adapter-conversion, pipeline, resource-cleanup fault injection, signal
comparison, and benchmark-matching tests. Coverage includes 45/90/180 degree
geometries, aspect-corrected image angles, invalid coordinates/confidence,
world-vs-image selection, empty detections, strict timestamps, squat partial/
consecutive/noisy transitions, jump dropout and landing confirmation,
irregular-time smoothing/derivatives, video inference failure cleanup, and
bounded output history.

The jump ground reference is a configurable image-space estimate, not a
physical ground plane. Current ROM support is limited to measurable landmark
triplets; axial shoulder/hip rotation, wrist deviation, and some ankle motions
cannot be measured robustly from these landmarks. The movement-smoothness and
ROM reference labels are informational. The reported engine latency is not
end-to-end camera latency. Accuracy claims need independent labels and should
be validated across camera views, subjects, occlusions, and movement speeds.

## Phase 9 — Manual ground truth and video 4

The local annotation application is
`python -m benchmarks.annotate_video --video <video> --annotations <json>`.
It provides play/pause, frame stepping/seeking with frame and timestamp
display, event marking, selected-event editing/deletion, and JSON export.
Events can be marked for squats, jumps, bicep curls, and shoulder presses.
Incomplete events are saved as `pending_annotations`; they cannot be marked
reviewed or scored. The UI does not run inference and does not read predictions.

The four annotation templates are `data/ground_truth_video_1.json` through
`data/ground_truth_video_4.json`. All remain empty and unreviewed. Squat
repetitions use start and visible return-to-standing completion frames, with
optional bottom frame. Jumps use takeoff and first visible landing frames.
Upper-body repetitions use start and completion frames. The evaluator matches
events one-to-one within ±3 frames by default, reporting TP/FP/FN,
precision/recall/F1 and signed delay. Squats and upper-body reps match on
completion, jumps match on landing, and takeoffs/landings are also evaluated
separately. Independent `angle_samples` are required for real angle-error
measurements.

The current video 4 benchmark is **8 predicted squats and 57 predicted
completed jumps**. Replaying its 11,385-frame saved pose trace produced 61
takeoff and 57 landing events. No current workspace report contains the
conflicting "5 jumps" figure; its source was not available to reproduce. The
57 count is an engine result, not a manually confirmed count. See
[`data/video_4_count_reconciliation.md`](./data/video_4_count_reconciliation.md)
and [`data/video_4_benchmark.md`](./data/video_4_benchmark.md).

For upper-body validation, record stable clips with visible shoulder, elbow,
and wrist, an unobstructed full range, and clear neutral start/end postures.
Prefer separate clips for curls and presses; use side/three-quarter view for
curl elbow flexion and sagittal shoulder elevation. Run the benchmark with the
matching `--exercise` option, manually annotate repetition boundaries, then
evaluate with that same option. Reference angle samples require an independent
measurement method; pose output is not its own ground truth.

All four event-accuracy reports currently say **unavailable** because no
reviewer has completed and confirmed labels. Validation must remain incomplete
until those labels are supplied.

| Phase 9 deliverable | Status | Evidence / remaining action |
|---|---|---|
| Local annotation workflow | Complete | `benchmarks.annotate_video`; manual labeling still required |
| Templates for videos 1–4 | Prepared, unreviewed | All event arrays empty; reviewer must annotate and confirm |
| Video 4 discrepancy | Reconciled as detector output | 57 landings / completed predictions, 61 takeoffs; no current workspace file with a count of 5 was found |
| Event scoring | Ready, not yet validly scored | Await reviewer-confirmed labels; default matching tolerance ±3 frames |
| Upper-body evaluation | Prepared | Separate mode flags and labels; suitable curl/press videos and reference angles still required |
| Automated tests | Passed | `pytest -q`: **76 passed** |
| Workspace diagnostics | Passed | Pylance reported no diagnostics |
