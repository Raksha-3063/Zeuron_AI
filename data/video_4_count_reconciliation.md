# Video 4 Jump-Count Reconciliation

## Result in the current workspace

The saved `data/video_4_benchmark.json` reports **57 predicted completed
jumps**. Replaying all **11,385** pose records in
`data/video_4_benchmark.jsonl` through the current `PipelineManager` also
produces a cumulative `jump_count` of **57**, with **57 `landing` events** and
**61 `takeoff` events**.

The benchmark's displayed jump count is therefore the detector's cumulative
completed-landing count, not the takeoff-event count and not a manually
verified count. The extra takeoffs do not each become a counted repetition
unless the detector later confirms a landing.

## Why a report may say 5

No current file in this workspace reports **5 jumps** for video 4. The
available video 4 benchmark JSON and Markdown both show 57, and the saved trace
replay reproduces 57. The separate multi-video summary only covers videos 1–3.
Without the other report or its input trace, its value of 5 cannot be traced to
a particular pipeline revision or counting method. The count was not edited to
force agreement.

## Ground-truth status

Neither 57 nor 5 should be treated as the correct real-world count until the
video is manually reviewed. The empty
[`ground_truth_video_4.json`](./ground_truth_video_4.json) template is reserved
for independent labels. The event evaluator will compare predictions with
those labels after a reviewer completes the full video and marks the template
reviewed.
