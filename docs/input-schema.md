# Input Schema

## Engine Frame Contract

The Python biomechanics engine consumes `PoseFrame` objects (defined in `biomechanics/models.py`), or JSONL records with the same structure:

```json
{
  "timestamp_ms": 1710000000120,
  "frame_id": 4,
  "image_width": 1280,
  "image_height": 720,
  "landmarks": [
    {"x": 0.51, "y": 0.22, "z": -0.14, "visibility": 0.99, "presence": 0.99}
  ],
  "world_landmarks": [
    {"x": 0.02, "y": -0.58, "z": -0.05, "visibility": 0.99, "presence": 0.99}
  ]
}
```

### Fields
- `timestamp_ms` (`int`): Monotonically increasing frame timestamp in milliseconds.
- `frame_id` (`int`): Sequential frame index (`0, 1, 2, ...`).
- `image_width`, `image_height` (`int`): Source frame dimensions (helpful if scaling normalized coordinates).
- `landmarks` (`list[Landmark]`): 33 MediaPipe Pose landmarks in normalized image space, or `[]` when no person is detected in that frame.
- `world_landmarks` (`list[Landmark]`, optional): 33 MediaPipe 3D world landmarks in meters (hip-centered), or `[]` when unavailable.

The pose processor selects the listed joints only when coordinates, visibility,
and presence are finite and both confidence fields meet the configured
threshold (0.3 by default). A missing or low-confidence joint is omitted rather
than replaced by a fabricated coordinate. `timestamp_ms` must increase
strictly between pipeline calls; the video adapter enforces this even if frame
timestamps derived from the source FPS round to the same millisecond.

---

## Key MediaPipe Pose Landmark Indices (33-point BlazePose layout)

```text
0   nose
11  left_shoulder
12  right_shoulder
13  left_elbow
14  right_elbow
15  left_wrist
16  right_wrist
23  left_hip
24  right_hip
25  left_knee
26  right_knee
27  left_ankle
28  right_ankle
29  left_heel
30  right_heel
31  left_foot_index
32  right_foot_index
```

---

## Ground-truth annotation workflow

The four files `data/ground_truth_video_1.json` through
`data/ground_truth_video_4.json` are **empty, unreviewed templates**. No labels
have been supplied or generated from engine predictions. Use the local
frame-stepping UI to review an original clip and save manual labels:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.annotate_video `
  --video test\video_1.mp4 `
  --annotations data\ground_truth_video_1.json
```

Run the same command for videos 2 and 3. For video 4, preserve its filename
case:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.annotate_video `
  --video test\Video_4.mp4 `
  --annotations data\ground_truth_video_4.json
```

The interface runs locally with OpenCV/Tkinter; it does not call cloud
services, run pose inference, or import detector predictions. Use Previous /
Next frame or the frame-number field to navigate, and Play/Pause to review
motion. The displayed frame index is zero-based, matching `PoseFrame.frame_id`;
the timestamp is frame/FPS.

1. At the first visible frame of a squat descent, click **Mark squat start**.
2. At the lowest position, click **Mark squat bottom**. This optional landmark
   helps review depth; count matching uses the completion frame.
3. When the person visibly returns to standing, click **Complete squat**.
4. For a jump, mark the first clearly airborne frame with **Mark jump takeoff**
   and the first visible ground-contact frame with **Mark jump landing**.
5. To label upper-body examples, use the corresponding curl/press start and
   completion buttons for each full movement cycle.
6. Select a listed or pending event to update one of its frame fields to the
   current frame, or delete it. Incomplete events are saved as
   `pending_annotations`, are not scored, and must be completed or removed
   before marking the clip reviewed.
7. Review the **entire** clip, including sections with no events. Only then
   enter the reviewer name, check the review confirmation, and save. Leave the
   review box unchecked until that work is actually done.

All four templates currently have empty event arrays. Do not copy model
outputs into them; the video 4 benchmark count is not ground truth.

Frame numbers are zero-based, matching `PoseFrame.frame_id`. Keep the video
filename, source FPS, and total frame count consistent with its metadata. Each
recorded event should have:

- `squat_repetitions`: `start_frame`, optional `bottom_frame`, and `end_frame`,
  with completion at the visible return-to-standing frame.
- `jump_repetitions`: separate `takeoff_frame` and `landing_frame`; each valid
  landing completes one jump repetition.
- `bicep_curl_repetitions` and `shoulder_press_repetitions`: `start_frame` and
  `end_frame` for each manually reviewed complete repetition.
- `movement_segments`: `movement`, `start_frame`, `end_frame`, optional `side`,
  and notes, for movement boundaries or exercise examples.
- `stationary_segments` / `moving_segments`: `label`, `start_frame`, and
  `end_frame`, selected by manual review for separate signal-quality analysis.
- `angle_samples`: `frame`, `joint`, `angle_deg`, plus `reference_method` and
  optionally `camera_view`. Use only a genuinely independent reference method.

The empty template shape is:

```json
{
  "schema_version": 1,
  "video_file": "test/video_1.mp4",
  "source_fps": 29.97002997,
  "total_frames": 387,
  "reviewer": null,
  "reviewed": false,
  "movement_segments": [],
  "squat_repetitions": [],
  "jump_repetitions": [],
  "bicep_curl_repetitions": [],
  "shoulder_press_repetitions": [],
  "stationary_segments": [],
  "moving_segments": [],
  "angle_samples": []
}
```

Only mark `reviewed: true` and provide `reviewer` after the entire clip has
been reviewed, including sections with no target events. Ambiguous or occluded
events should be noted, not guessed. Use a frame tolerance appropriate to
sampling: the evaluator defaults to ±3 frames and reports frame and timestamp
delay. Its one-to-one matcher maximizes matched event count, then minimizes
total frame error. Squat repetitions are matched at `end_frame`; jump
repetitions at `landing_frame`; takeoff and landing are also reported
separately. Empty/unreviewed templates return **accuracy unavailable**, not a
zero-error or perfect score.

Run scoring for one reviewed video:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.evaluate_annotations `
  --trace data\video_1_benchmark.jsonl `
  --annotations data\ground_truth_video_1.json `
  --tolerance-frames 3 `
  --report data\video_1_accuracy.json
```

The scorer loads the specified pose JSONL trace and reruns the current
`PipelineManager` over its pose frames; it does not read predictions from a
rendered MP4. It matches predicted events to the annotation frame fields and
uses the source-trace timestamp for delay calculations. Squat and upper-body
rep completion frames, jump landing frames, and jump takeoff frames are matched
as separate event sets.

For upper-body scoring, add the matching `--exercise bicep_curl` or
`--exercise shoulder_press` flag. The evaluator matches complete repetition
completion frames one-to-one within tolerance. Angle scoring reports MAE,
RMSE, and maximum absolute error from valid, matched independent angle
samples. It does not treat the engine's own output as reference. Shoulder
abduction samples are only meaningful with a verified frontal camera view and
an independent angle reference; sagittal shoulder flexion must not be
relabeled as abduction.
