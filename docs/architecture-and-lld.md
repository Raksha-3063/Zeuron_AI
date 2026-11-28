# Architecture, LLD & Real-Time Streaming Notes

> **Note:** This architecture note describes the assessment exercise modeled on CV exergame/physio streaming patterns. All submitted work is strictly for technical evaluation and will not be used in Zeuron's production systems.

---

## Streaming Dataflow

```text
Video / Camera Frame (OpenCV)
   │
   ▼
MediaPipe Pose Landmarker (VIDEO mode)
   │  33 normalized landmarks (0..1, +y down)
   │  33 world landmarks (meters, hip-centered)
   ▼
Adapter (adapters/mediapipe_video_runner.py)
   │  PoseFrame(timestamp_ms, frame_id, landmarks, world_landmarks)
   ▼
PoseProcessor (biomechanics/pose_processor.py)
   │  Joint selection, visibility gating, tracking-valid check
   ▼
Smoothing / Filtering (biomechanics/smoothing.py)
   │  Timestamp-aware denoising (jitter vs. phase lag tradeoff)
   ▼
Angle & Kinematic Estimation (angle_calculator.py, kinematics.py, rom.py)
   │  2D/3D joint flexion proxies, ROM summaries, angular/vertical derivatives
   ▼
Exercise Analytics (squat_analytics.py, jump_analytics.py,
                    upper_body_analytics.py)
   │  Independent squat-depth/repetition and bilateral jump state
   ▼
PipelineOutput + Latency Metrics (pipeline.py)
```

---

## Coordinate Systems

MediaPipe Pose Landmarker outputs **two** distinct landmark sets:

1. **Normalized Image Landmarks (`pose_landmarks`):**
   - `x` in `[0, 1]` left → right
   - `y` in `[0, 1]` top → bottom
   - `z` is an image-model depth estimate, not metric depth.
   - 2D angle geometry first scales x and y by source width and height, so
     normalized axes retain the image's pixel aspect ratio.

2. **3D World Landmarks (`pose_world_landmarks`):**
   - Coordinates in **meters**, with the origin at the midpoint between hips.
   - These model-local coordinates are used for 3D angles; image vertical is
     not assumed to be world up.

Joint angles prefer world landmarks whenever supplied; jump vertical motion
uses normalized image y because ground references are also image-space. Negative
image-y velocity means upward motion.

## Metric Groups and Angle Conventions

`PipelineOutput` exposes separate `joint_rom`, `squat`, `jump`, and
`movement_quality` groups. `compute_pose_joint_angles` prefers MediaPipe world
landmarks whenever world data is supplied. Image landmarks are used only when
world landmarks are absent; incomplete world triplets are omitted instead of
silently switching coordinate systems. Elbow, wrist, hip, and knee flexion
proxies are `180° - included angle`, so a straight limb is approximately `0°`
flexion. `PipelineOutput.joint_rom` values are flexion proxies;
`PipelineOutput.angles` stores included internal angles (`180° - flexion`)
for elbow, hip, knee, wrist, and ankle. The shoulder fields instead expose
shoulder elevation/flexion in a sagittal view; their numerical meaning is
view-dependent. For shoulder elevation, the angle between the shoulder-to-hip
and shoulder-to-elbow vectors is 0° with the arm at the side and approaches
180° overhead. The same geometry is shoulder abduction only when the camera
view is frontal; `compute_pose_shoulder_abduction` makes that assumption
explicit. The included angle is
`acos(clamp((BA · BC) / (|BA| |BC|), -1, 1))`. Zero-length and non-finite
vectors produce `NaN` at the numeric helper and are omitted from ROM output.
Image x/y are converted to pixel coordinates before 2D geometry; world
coordinates remain in meters. ROM summaries track current/minimum/maximum/
average, excursion, angular velocity, and angular acceleration using actual
timestamps and seconds. Visibility and presence are finite values in `[0, 1]`;
both must meet the default `0.3` threshold.

Squat depth ranges are configurable in `SquatAnalyzer` and a category is
reported only when both hip and knee maxima fit that category's bands. Jump
takeoff requires coordinated upward image-space motion of both ankles and the
hip center (`y` increases downward, so upward velocity is negative). Landing
requires coordinated downward motion and both ankles returning within a
configurable tolerance of their grounded image-height references. This is a
pose-based contact estimate, not direct force/contact sensing. Flight time and
height are estimates, with height calculated as `g * t² / 8` under the
symmetric-flight assumption. Reference comparisons are informational, not
medical diagnoses.

Upper-body exercise analytics uses independent low-angle/peak/return
state-machines for bicep curls (elbow flexion) and shoulder presses (shoulder
elevation, sagittal view). Counts are emitted only after the movement returns
to the configured start-angle band after reaching its peak threshold. The
pipeline averages valid left/right measurements; missing angles are skipped,
and a tracking gap beyond the configured maximum cancels an incomplete rep.
The default angle thresholds are configurable via
`PipelineManager(exercise_thresholds=...)`; they are assignment defaults, not
clinical recommendations. These detectors are disabled unless explicitly
selected with `active_exercises` in `PipelineManager`, or repeatable
`--exercise bicep_curl` / `--exercise shoulder_press` options in the video and
benchmark CLIs. This prevents unrelated movement, such as a jump arm swing,
from being reported as an upper-body repetition. Rep counts and states appear
in `PipelineOutput`; overlays and benchmark summaries mark an unselected
exercise as "Mode off"/"off", not as a measured zero.

The pipeline evaluates jump motion before squat reps. Jump tracking does not
depend on knee-angle visibility. Squat rep counting pauses during an airborne
phase and on takeoff/landing frames. Once a jump lands, a completed squat whose
interval overlaps the jump or its configurable preparation window (600 ms by
default) is removed from the squat total. A tracking interruption during a
candidate jump preserves the active airborne candidate only while the last
valid observation is within the 250 ms maximum gap. A reacquired valid pose
must still confirm a ground-return landing; a longer gap cancels the candidate
without counting it. Squat output exposes the current `standing`, `descending`,
`bottom`, or `ascending` phase.

The pose processor filters incomplete, non-finite, low-visibility, and
low-presence joints before indexing them. A frame missing hip landmarks
produces an explicit tracking-lost output rather than stale angles. Pipeline
timestamps must be strictly increasing; finite-difference helpers return
`NaN` for invalid intervals, while the jump analyzer resets an incomplete
phase after a dropped-frame gap greater than 250 ms. A brief tracking dropout
inside that interval can bridge one missing sample without counting a jump;
the candidate remains uncounted until landing.
After a confirmed landing, a 250 ms default takeoff cooldown prevents a noisy
retrigger; the single active airborne latch and ground-return guard provide
additional phase hysteresis.

The jump analyzer estimates a separate grounded image-height reference per
ankle. It initializes from the first valid grounded sample and updates with a
timestamp-independent EMA (default alpha 0.1) only while not airborne and
already near the established reference, preventing a reacquired mid-air pose
from becoming the new ground level. The default landing tolerance is 0.06
normalized image units; tune it for the camera and subject scale and validate
it against annotated landings.

`TimestampEMAFilter` adapts its update factor to elapsed frame time and holds
the last valid value when given a non-finite sample. Recorded-trace analysis
selected a 40 ms time constant as a lower-lag compromise: on the 343-frame
video-3 trace it reduced bilateral knee RMS frame-step change by 19.0% and
20.3%; estimated cross-correlation lag was 0 ms on the left and 34.6 ms on the
right. The measure includes real movement and tracking noise, not just sensor
jitter. The 80 ms option reduced knee step change by about 35% but generally
added roughly one 35 ms frame of estimated lag. `PipelineManager` keeps
only the most recent 256 outputs by default (configurable with `history_size`).
ROM accumulators use constant memory per joint; their averages and extrema are
session-to-date. Tracking loss resets derivative/filter continuity without
discarding accumulated ROM or completed repetition counts.

The video adapter yields one pose frame at a time through the renderer and
trace writer. `PipelineManager` retains at most 256 recent outputs by default;
the full-pipeline benchmark reports the maximum observed history size and
in-flight frame count. A single recorded-file run is offline/unpaced and must
not be represented as a live camera throughput measurement.

These are geometric proxies, not all of the movements listed in a clinical ROM
chart. In particular, axial shoulder/hip rotation, wrist deviation, and
camera-independent ankle dorsiflexion require coordinate frames and landmark
geometry that this lightweight pose model does not provide. Their values must
not be presented as clinically validated measurements.

Per-frame `processing_latency_ms` and its reciprocal `processing_fps` measure
the post-landmark Python engine only, not MediaPipe inference, video I/O,
rendering, or trace writing. The overlay labels this value **Core FPS** to make
the scope explicit. For whole-application throughput use
`benchmarks.video_benchmark`, which measures every stage on the source video.
The movement smoothness score is a simple normalized inverse of mean absolute
angular acceleration (`1 / (1 + acceleration / 1000)`), intended only for
within-session feedback. It is not a validated clinical smoothness measure.

---

## Real-Time Streaming & Latency Budget

For smooth 60 FPS exergame / physio biofeedback:
- Total frame budget: **16.67 ms** (at 30 FPS: **33.33 ms**).
- Because MediaPipe inference takes most of that budget on CPU/mobile, the **post-landmark biomechanics pipeline** (`PipelineManager.process_frame`) should stay well under **2.0 ms p99** in Python (and sub-100 µs in C++).
- Streaming rules to enforce:
  - **Bounded memory (`O(1)` per frame):** Long sessions (15–30 min physio routines) must never grow buffers without limit.
  - **Timestamp-driven (`dt`):** Real cameras drop frames and vary FPS; filters and derivatives must use `timestamp_ms`, not fixed `16 ms` assumptions.
  - **Graceful degradation:** Temporary occlusion or `0` detected poses must not crash the pipeline or poison filter state with `NaN`.

  ## Benchmark methodology and current recorded result

  `benchmarks.video_benchmark` reruns local MediaPipe VIDEO inference and the
  existing renderer on each source clip. The reported per-frame latency
  percentiles use nearest-rank percentiles. `mediapipe_inference_ms` is the
  `detect_for_video` call; `biomechanics_ms` is
  `PipelineManager.process_frame`; `render_ms` covers resize, skeleton/table
  drawing, and MP4 writing; `end_to_end` runs from the first source decode through
  inference, the renderer's second source decode, engine, render/write, and JSONL
  trace write. Effective FPS is completed outputs divided by benchmark wall time;
  the recorded file is processed unpaced, not as a real-time camera stream.
  Process working set is sampled every 30 completed frames.

  The latest all-video run processed 387/387, 657/657, and 343/343 frames,
  respectively, with 0% unprocessed frames. Effective offline throughput was
  8.65, 9.75, and 8.89 FPS; video 3's end-to-end P50/P95/P99 was
  99.883/135.548/202.163 ms and its peak sampled working set was 249.0 MB.
  Upper-body exercise modes were off in these runs; they are not recorded as
  zero detections. These are local unpaced results, not a platform-wide
  performance guarantee. See
  [`../data/video_benchmark_summary.md`](../data/video_benchmark_summary.md),
  [`../data/video_3_benchmark.md`](../data/video_3_benchmark.md)
  and [`../data/video_3_signal_quality.md`](../data/video_3_signal_quality.md)
  for the full stage tables and EMA sweep.

  The saved video trace contains 6 takeoffs and 6 confirmed landings. At frame
  187, the subject visibly takes off; one ankle observation is missing during
  flight. Bridging that brief dropout allowed the later ground-return at frame
  203 to confirm the event. No count is emitted at takeoff alone.
