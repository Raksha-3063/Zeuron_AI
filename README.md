# Zeuron Assignment — Streaming CV Biomechanics Engine (Python + Optional C++)

> **Evaluation-Only & IP Notice:**  
> This repository and any code, tests, benchmarks, documentation, or recorded test clips you submit are used **strictly for technical evaluation**. **Your work will strictly not be used in Zeuron's production systems or commercial products** — this assignment is solely an evaluation exercise modeled on engineering problems we have already implemented internally at Zeuron.

> **Local Execution Only (No External APIs):**  
> All pose inference (MediaPipe Pose Landmarker `.task` model) and biomechanics processing must run **100% locally on your machine**. Do **not** call any external cloud APIs or hosted inference services.

> **AI / LLM Policy:**  
> You are **free to use LLMs and AI coding assistants** as productivity tools. However, we evaluate **your** engineering judgment—not raw AI output. Submissions with unverified "AI slop" (generic tests, hallucinated metrics, mismatched UML diagrams, or unexplained code) will not pass evaluation. You must demonstrate clear understanding of the **low-level design, UML diagrams, coordinate/signal math, test cases, and benchmark results** (and be ready to walk through them in a follow-up discussion).

---

## Overview

This repository is the starter codebase for the **Zeuron Assignment**:
- Full brief: [`assessments/assignment.md`](./assessments/assignment.md)

The codebase implements a minimal, **intentionally flawed** streaming pose-to-biomechanics pipeline (goniometric/joint angles, smoothing, kinematic velocities, squat rep counting, and jump analytics such as flight time and jump height) designed around CV exergames and physiotherapy applications.

Your goal is to:
1. **Run MediaPipe Pose Landmarker on a short video you record yourself** and stream frames into the engine.
2. **Diagnose and fix** real numerical, coordinate-frame, signal-processing, and state-machine defects.
3. **Improve signal quality & low-level design (LLD)** so smoothing, buffering, and streaming remain responsive under real-time frame budgets.
4. **Build a rigorous test suite & evaluation benchmark** (accuracy, jitter, lag, fault injection, and latency).
5. *(Optional)* Port the hot-path core into **C++17** (see [`cpp_core/`](./cpp_core/)) if you want to demonstrate lower latency / zero-allocation streaming performance.

---

## Layout

```text
adapters/       MediaPipe video runner & frame conversion boundary
assessments/    Assignment brief, recording guide, and rubric
biomechanics/   Core streaming Python engine (intentionally imperfect)
benchmarks/     Latency & accuracy evaluation harness
cpp_core/       Optional C++17 streaming core + CMake/CTest starter
docs/           Architecture/LLD notes, input schema, and MediaPipe guide
tests/          Starter smoke tests (expand with white-box & fault tests)
```

---

## Quick Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run starter tests:

```bash
pytest
# or with zero external deps:
python3 -m unittest discover -s tests -v
```

Run the latency benchmark. If the default trace is empty or missing, it labels
the results as a synthetic fallback:

```bash
python3 -m benchmarks.run_benchmark
```

Process a local video with the bundled Pose Landmarker and write a trace plus
annotated MP4 (run from the repository root):

```powershell
.\.venv\Scripts\python.exe -m adapters.mediapipe_video_runner `
  --video test\video_3.mp4 `
  --model models\pose_landmarker_full.task `
  --out data\video_3_session.jsonl `
  --render test\video_3_measured.mp4
```

Add `--display` to show the processed stream while it runs (press `q` to stop).
The overlay's **Core FPS** is only the post-landmark Python biomechanics rate;
it excludes MediaPipe inference, video I/O, rendering, and trace writing.

Measure each stage by rerunning all four actual videos through the same local
inference and rendering pipeline (each run is unpaced offline processing):

```powershell
foreach ($name in @("video_1", "video_2", "video_3", "video_4")) {
  .\.venv\Scripts\python.exe -m benchmarks.video_benchmark `
    --video "test\$name.mp4" `
    --model models\pose_landmarker_full.task `
    --trace "data\${name}_benchmark.jsonl" `
    --render "test\${name}_benchmark.mp4" `
    --report "data\${name}_benchmark.json"
  if ($LASTEXITCODE -ne 0) { throw "Benchmark failed for $name" }
}

.\.venv\Scripts\python.exe -m benchmarks.summarize_video_benchmarks
```

Per-video reports include MediaPipe inference, biomechanics, rendering,
end-to-end latency percentiles, offline effective FPS, unprocessed frames,
sampled process working-set memory, and observed pipeline-history buffering.
The combined report is `data/video_benchmark_summary.md` and `.json`. Offline
throughput is not a real-time camera guarantee.

Compare raw and timestamp-EMA landmark/joint-angle signals across time
constants for each saved trace:

```powershell
foreach ($name in @("video_1", "video_2", "video_3", "video_4")) {
  .\.venv\Scripts\python.exe -m benchmarks.signal_quality `
    --trace "data\${name}_benchmark.jsonl" `
    --annotations "data\ground_truth_${name}.json" `
    --json "data\${name}_signal_quality.json"
  if ($LASTEXITCODE -ne 0) { throw "Signal analysis failed for $name" }
}
```

Stationary-versus-moving jitter comparisons are emitted only after those
segments have been manually annotated and the annotation file is marked
reviewed. Dropout counts and reappearance timing are measured directly from the
pose trace; they are not smoothing recovery latency.

Manually review each original video and fill its dedicated annotation file:
`data/ground_truth_video_1.json`, `data/ground_truth_video_2.json`, and
`data/ground_truth_video_3.json`, and `data/ground_truth_video_4.json`. Use the
local frame-stepping annotation interface, for example:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.annotate_video `
  --video test\Video_4.mp4 `
  --annotations data\ground_truth_video_4.json
```

Follow
[`docs/input-schema.md`](./docs/input-schema.md). The files are intentionally
unreviewed and contain no predicted labels. Score a reviewed file with:

```powershell
foreach ($name in @("video_1", "video_2", "video_3", "video_4")) {
  .\.venv\Scripts\python.exe -m benchmarks.evaluate_annotations `
    --trace "data\${name}_benchmark.jsonl" `
    --annotations "data\ground_truth_${name}.json" `
    --tolerance-frames 3 `
    --report "data\${name}_accuracy.json"
  if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $name" }
}
```

Video 4 uses the same command with `--trace data\video_4_benchmark.jsonl`,
`--annotations data\ground_truth_video_4.json`, and output
`data\video_4_accuracy.json`. Upper-body evaluation also requires the matching
`--exercise bicep_curl` or `--exercise shoulder_press` flag. The scorer reports
event precision/recall/F1, TP/FP/FN, event delay, and errors for independently
measured angle samples. Results remain unavailable until annotations are
manually reviewed. Verify the mathematical geometry independently with:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.validate_angle_geometry
```

This checks constructed 2D reference angles only and is not clinical validation.

The pipeline also exposes configurable, separate bicep-curl and shoulder-press
repetition state machines. Default thresholds are configurable through
`PipelineManager(exercise_thresholds=...)`. Upper-body repetition detection is
disabled by default to avoid classifying unrelated arm motion (such as jump
swings) as exercise reps. Select the intended mode explicitly with repeatable
`--exercise` options:

```powershell
.\.venv\Scripts\python.exe -m adapters.mediapipe_video_runner `
  --video test\video_1.mp4 `
  --model models\pose_landmarker_full.task `
  --out data\video_1_session.jsonl `
  --render test\video_1_measured.mp4 `
  --exercise bicep_curl
```

Use `--exercise shoulder_press` to select presses, or provide both options to
enable both detectors. Benchmark runs accept the same `--exercise` options.
Their reps and phases are returned in `PipelineOutput.exercise_counts`,
`exercise_states`, and exercise events. The renderer includes elbow/shoulder
angles and displays "Mode off" for unselected counts.

For upper-body validation, capture a stable side/three-quarter view with the
shoulder, elbow, and wrist visible throughout the whole movement. Keep the
camera and subject stationary in frame, use even lighting, avoid occlusion,
and record a neutral start, full movement, and return to neutral. Prefer one
exercise per clip. The curl detector uses elbow flexion; the press detector
uses sagittal shoulder elevation. Mark the full manual start/end repetition in
the annotation UI, enable the same mode for evaluation, and add independent
`angle_samples` only when measured with a documented reference method. These
pose estimates are not clinical measurements.

Replace the example video paths below with the recorded clip. The annotation
UI creates a blank JSON file if the annotation output does not exist; label it
manually before evaluation:

```powershell
# Bicep curl benchmark and scoring
.\.venv\Scripts\python.exe -m benchmarks.video_benchmark `
  --video test\bicep_curl_video.mp4 `
  --model models\pose_landmarker_full.task `
  --trace data\bicep_curl_trace.jsonl `
  --render test\bicep_curl_measured.mp4 `
  --report data\bicep_curl_benchmark.json `
  --exercise bicep_curl

.\.venv\Scripts\python.exe -m benchmarks.annotate_video `
  --video test\bicep_curl_video.mp4 `
  --annotations data\ground_truth_bicep_curl.json

.\.venv\Scripts\python.exe -m benchmarks.evaluate_annotations `
  --trace data\bicep_curl_trace.jsonl `
  --annotations data\ground_truth_bicep_curl.json `
  --tolerance-frames 3 `
  --exercise bicep_curl `
  --report data\bicep_curl_accuracy.json

# Shoulder press benchmark and scoring (use a suitable press clip)
.\.venv\Scripts\python.exe -m benchmarks.video_benchmark `
  --video test\shoulder_press_video.mp4 `
  --model models\pose_landmarker_full.task `
  --trace data\shoulder_press_trace.jsonl `
  --render test\shoulder_press_measured.mp4 `
  --report data\shoulder_press_benchmark.json `
  --exercise shoulder_press

.\.venv\Scripts\python.exe -m benchmarks.annotate_video `
  --video test\shoulder_press_video.mp4 `
  --annotations data\ground_truth_shoulder_press.json

.\.venv\Scripts\python.exe -m benchmarks.evaluate_annotations `
  --trace data\shoulder_press_trace.jsonl `
  --annotations data\ground_truth_shoulder_press.json `
  --tolerance-frames 3 `
  --exercise shoulder_press `
  --report data\shoulder_press_accuracy.json
```

For joint-angle errors, add independently measured entries to `angle_samples`
in the annotation JSON (for example `left_elbow` or `left_shoulder`), then
evaluate with that same trace. The evaluator reports MAE, RMSE, and maximum
absolute error for samples whose corresponding engine metric is available.
Shoulder abduction is only interpreted by
`compute_pose_shoulder_abduction` for a known frontal camera view; the
shoulder-press detector uses sagittal shoulder-flexion geometry instead.

See [`DESIGN_AND_EVAL.md`](./DESIGN_AND_EVAL.md) for formulas, test evidence,
measured results, diagrams, and known limitations.

Regenerate the annotated videos for all three existing traces and create
comparable CSV, JSON, and Markdown summary tables:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.summarize_videos
```

The summary outputs are written to `data/video_summary.csv`,
`data/video_summary.json`, and `data/video_summary.md`. Each MP4 has compact,
separate Joint Angles and Activity tables; the output is upscaled 2× so small
type remains readable without covering as much of the source frame.

Optional C++ build & test:

```bash
cmake -S cpp_core -B cpp_core/build
cmake --build cpp_core/build
ctest --test-dir cpp_core/build --output-on-failure
```

---

## Key Documentation
- [`assessments/assignment.md`](./assessments/assignment.md) — Task instructions, video capture guide, deliverables, and grading rubric
- [`docs/architecture-and-lld.md`](./docs/architecture-and-lld.md) — Streaming architecture, coordinate spaces, and latency targets
- [`docs/input-schema.md`](./docs/input-schema.md) — Engine frame schema (2D normalized + 3D world landmarks)
- [`docs/mediapipe-setup.md`](./docs/mediapipe-setup.md) — Setting up MediaPipe Pose Landmarker in Python on recorded video
- [`docs/goniometer_range.jpeg`](./docs/goniometer_range.jpeg) — Clinical goniometry normal Range of Motion (ROM) reference chart
