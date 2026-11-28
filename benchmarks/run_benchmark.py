"""Replay a landmark trace and report latency, signal statistics, and optional accuracy.

Measures per-frame streaming latency (`p50`, `p95`, `p99`) on either a recorded
JSONL MediaPipe trace or a fallback synthetic sequence.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from adapters.mediapipe_video_runner import load_frames_jsonl
from biomechanics.angle_calculator import compute_pose_joint_angles
from biomechanics.models import Landmark, PipelineOutput, PoseFrame
from biomechanics.pipeline import PipelineManager


def _build_synthetic_sequence(num_frames: int = 300, fps: int = 30) -> list[PoseFrame]:
    frames: list[PoseFrame] = []
    dt_ms = round(1000 / fps)
    for i in range(num_frames):
        landmarks = [Landmark(x=0.5, y=0.5, z=0.0, visibility=0.99) for _ in range(33)]
        landmarks[11] = Landmark(x=0.45, y=0.25, z=0.0, visibility=0.99)
        landmarks[12] = Landmark(x=0.55, y=0.25, z=0.0, visibility=0.99)
        landmarks[13] = Landmark(x=0.43, y=0.38, z=0.0, visibility=0.99)
        landmarks[14] = Landmark(x=0.57, y=0.38, z=0.0, visibility=0.99)
        landmarks[15] = Landmark(x=0.42, y=0.50, z=0.0, visibility=0.99)
        landmarks[16] = Landmark(x=0.58, y=0.50, z=0.0, visibility=0.99)
        landmarks[23] = Landmark(x=0.46, y=0.52, z=0.0, visibility=0.99)
        landmarks[24] = Landmark(x=0.54, y=0.52, z=0.0, visibility=0.99)
        landmarks[25] = Landmark(x=0.46, y=0.71, z=0.0, visibility=0.99)
        landmarks[26] = Landmark(x=0.54, y=0.71, z=0.0, visibility=0.99)
        landmarks[27] = Landmark(x=0.46, y=0.90, z=0.0, visibility=0.99)
        landmarks[28] = Landmark(x=0.54, y=0.90, z=0.0, visibility=0.99)
        frames.append(
            PoseFrame(
                timestamp_ms=i * dt_ms,
                frame_id=i,
                landmarks=landmarks,
            )
        )
    return frames


def percentile(sorted_values: list[float], pct: float) -> float:
    if not 0.0 <= pct <= 100.0:
        raise ValueError("percentile must be in [0, 100]")
    if not sorted_values:
        return 0.0
    idx = min(
        len(sorted_values) - 1,
        max(0, math.ceil((pct / 100.0) * len(sorted_values)) - 1),
    )
    return sorted_values[idx]


def _score_event_times(
    predicted_ms: list[int],
    expected_ms: list[int],
    tolerance_ms: int,
) -> dict[str, int | float | None]:
    if tolerance_ms < 0:
        raise ValueError("tolerance_ms must be non-negative")
    predictions = sorted(predicted_ms)
    expected = sorted(expected_ms)
    predicted_index = 0
    expected_index = 0
    delays_ms: list[int] = []
    false_positives = 0
    false_negatives = 0
    while predicted_index < len(predictions) and expected_index < len(expected):
        delay_ms = predictions[predicted_index] - expected[expected_index]
        if abs(delay_ms) <= tolerance_ms:
            delays_ms.append(delay_ms)
            predicted_index += 1
            expected_index += 1
        elif delay_ms < 0:
            false_positives += 1
            predicted_index += 1
        else:
            false_negatives += 1
            expected_index += 1
    false_positives += len(predictions) - predicted_index
    false_negatives += len(expected) - expected_index
    true_positives = len(delays_ms)
    precision = (
        true_positives / len(predictions)
        if predictions
        else (1.0 if not expected else 0.0)
    )
    recall = (
        true_positives / len(expected)
        if expected
        else (1.0 if not predictions else 0.0)
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0.0
        else 0.0
    )
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_detection_delay_ms": (
            statistics.fmean(delays_ms) if delays_ms else None
        ),
        "mean_absolute_detection_delay_ms": (
            statistics.fmean(abs(delay) for delay in delays_ms)
            if delays_ms
            else None
        ),
    }


def _angle_error(
    outputs: list[PipelineOutput],
    annotations: list[dict[str, object]],
    tolerance_ms: int,
) -> dict[str, int | float | None]:
    errors: list[float] = []
    unmatched = 0
    for annotation in annotations:
        timestamp_ms = int(annotation["timestamp_ms"])
        joint = str(annotation["joint"])
        reference_deg = float(annotation["angle_deg"])
        candidates = [
            output
            for output in outputs
            if abs(output.timestamp_ms - timestamp_ms) <= tolerance_ms
            and joint in output.joint_rom
        ]
        if not candidates or not math.isfinite(reference_deg):
            unmatched += 1
            continue
        nearest = min(candidates, key=lambda output: abs(output.timestamp_ms - timestamp_ms))
        measured_deg = nearest.joint_rom[joint].current_angle_deg
        if math.isfinite(measured_deg):
            errors.append(abs(measured_deg - reference_deg))
        else:
            unmatched += 1
    return {
        "annotated_samples": len(annotations),
        "matched_samples": len(errors),
        "unmatched_samples": unmatched,
        "mean_absolute_error_deg": statistics.fmean(errors) if errors else None,
    }


def _event_times(outputs: list[PipelineOutput], event_type: str) -> list[int]:
    return sorted(
        event.timestamp_ms
        for output in outputs
        for event in output.events
        if event.event_type == event_type
    )


def _load_ground_truth(path: Path | None) -> dict[str, object] | None:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Ground truth must be a JSON object: {path}")
    return data


def _mean_knee_flexion(frame: PoseFrame) -> float:
    angles = compute_pose_joint_angles(frame)
    values = [
        angles[name]
        for name in ("left_knee", "right_knee")
        if name in angles and math.isfinite(angles[name])
    ]
    return sum(values) / len(values) if values else math.nan


def _stddev(values: list[float]) -> float | None:
    finite_values = [value for value in values if math.isfinite(value)]
    return statistics.pstdev(finite_values) if len(finite_values) >= 2 else None


def run_benchmark(
    trace_path: Path | None,
    ground_truth_path: Path | None = None,
    *,
    event_tolerance_ms: int = 500,
) -> None:
    if event_tolerance_ms < 0:
        raise ValueError("event_tolerance_ms must be non-negative")
    if trace_path and trace_path.is_file() and trace_path.stat().st_size:
        frames = load_frames_jsonl(trace_path)
        source_label = str(trace_path)
    else:
        frames = _build_synthetic_sequence()
        source_label = "synthetic_fallback (record your video trace for real eval)"

    pipeline = PipelineManager()
    latencies_ms: list[float] = []
    outputs: list[PipelineOutput] = []
    raw_knee_angles: list[float] = []

    for frame in frames:
        t0 = time.perf_counter_ns()
        out = pipeline.process_frame(frame)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        latencies_ms.append(elapsed_ms)
        outputs.append(out)
        raw_knee_angles.append(_mean_knee_flexion(frame))

    sorted_lat = sorted(latencies_ms)
    last = outputs[-1] if outputs else None
    smoothed_knee_angles = [o.metrics.smoothed_knee_angle for o in outputs]

    print(f"Benchmark source : {source_label}")
    print(f"Frames processed : {len(outputs)}")
    print(f"Core latency p50 (ms): {percentile(sorted_lat, 50):.4f}")
    print(f"Core latency p95 (ms): {percentile(sorted_lat, 95):.4f}")
    print(f"Core latency p99 (ms): {percentile(sorted_lat, 99):.4f}")
    if len(smoothed_knee_angles) > 1:
        raw_peaks = [
            (frame.timestamp_ms, angle)
            for frame, angle in zip(frames, raw_knee_angles)
            if math.isfinite(angle)
        ]
        smoothed_peaks = [
            (output.timestamp_ms, output.metrics.smoothed_knee_angle)
            for output in outputs
            if math.isfinite(output.metrics.smoothed_knee_angle)
        ]
        if raw_peaks and smoothed_peaks:
            raw_peak_ms = max(raw_peaks, key=lambda item: item[1])[0]
            smoothed_peak_ms = max(smoothed_peaks, key=lambda item: item[1])[0]
            print(
                "Peak lag estimate : "
                f"{smoothed_peak_ms - raw_peak_ms} ms "
                "(smoothed-vs-raw peak timestamp; not a ground-truth delay)"
            )
    if last is not None:
        print(f"Squat count      : {last.squat_count}")
        print(f"Jump count       : {last.jump_count}")
    ground_truth = _load_ground_truth(ground_truth_path)
    if ground_truth is None:
        raw_jitter = _stddev(raw_knee_angles)
        filtered_jitter = _stddev([
            output.metrics.smoothed_knee_angle
            for output in outputs
            if math.isfinite(output.metrics.smoothed_knee_angle)
        ])
        print(
            "Knee angle std   : raw "
            + (f"{raw_jitter:.4f}" if raw_jitter is not None else "n/a")
            + " deg; EMA "
            + (f"{filtered_jitter:.4f}" if filtered_jitter is not None else "n/a")
            + " deg (whole trace; includes movement, not a static-window jitter value)"
        )
        print(
            "Accuracy metrics : unavailable; supply an independently annotated "
            "ground-truth JSON with --ground-truth"
        )
    else:
        squat_annotations = ground_truth.get("squats", [])
        jump_annotations = ground_truth.get("jumps", [])
        if not isinstance(squat_annotations, list) or not isinstance(jump_annotations, list):
            raise ValueError("Ground-truth 'squats' and 'jumps' fields must be arrays")
        if any(not isinstance(item, dict) or "end_ms" not in item for item in squat_annotations):
            raise ValueError("Each ground-truth squat must contain an end_ms timestamp")
        if any(
            not isinstance(item, dict)
            or "takeoff_ms" not in item
            or "landing_ms" not in item
            for item in jump_annotations
        ):
            raise ValueError(
                "Each ground-truth jump must contain takeoff_ms and landing_ms"
            )
        expected_squat_times = [int(item["end_ms"]) for item in squat_annotations]
        expected_takeoff_times = [int(item["takeoff_ms"]) for item in jump_annotations]
        expected_landing_times = [int(item["landing_ms"]) for item in jump_annotations]
        squat_score = _score_event_times(
            _event_times(outputs, "squat_rep"),
            expected_squat_times,
            event_tolerance_ms,
        )
        takeoff_score = _score_event_times(
            _event_times(outputs, "takeoff"),
            expected_takeoff_times,
            event_tolerance_ms,
        )
        landing_score = _score_event_times(
            _event_times(outputs, "landing"),
            expected_landing_times,
            event_tolerance_ms,
        )
        print(f"Ground truth     : {ground_truth_path}")
        print(
            "Squat events     : "
            f"P={squat_score['precision']:.3f} "
            f"R={squat_score['recall']:.3f} F1={squat_score['f1']:.3f} "
            f"FP={squat_score['false_positives']} "
            f"FN={squat_score['false_negatives']} "
            f"mean delay={squat_score['mean_detection_delay_ms']}"
        )
        print(
            "Takeoff events   : "
            f"P={takeoff_score['precision']:.3f} "
            f"R={takeoff_score['recall']:.3f} F1={takeoff_score['f1']:.3f} "
            f"FP={takeoff_score['false_positives']} "
            f"FN={takeoff_score['false_negatives']} "
            f"mean delay={takeoff_score['mean_detection_delay_ms']}"
        )
        print(
            "Landing events   : "
            f"P={landing_score['precision']:.3f} "
            f"R={landing_score['recall']:.3f} F1={landing_score['f1']:.3f} "
            f"FP={landing_score['false_positives']} "
            f"FN={landing_score['false_negatives']} "
            f"mean delay={landing_score['mean_detection_delay_ms']}"
        )
        angle_annotations = ground_truth.get("angle_samples", [])
        if not isinstance(angle_annotations, list) or any(
            not isinstance(item, dict)
            or not {"timestamp_ms", "joint", "angle_deg"} <= item.keys()
            for item in angle_annotations
        ):
            raise ValueError(
                "Ground-truth angle_samples must contain timestamp_ms, joint, and angle_deg"
            )
        angle_score = _angle_error(outputs, angle_annotations, event_tolerance_ms)
        print(
            "Angle MAE        : "
            f"{angle_score['mean_absolute_error_deg']} deg "
            f"({angle_score['matched_samples']}/{angle_score['annotated_samples']} matched)"
        )
        standing_window = ground_truth.get("standing_window_ms")
        if (
            isinstance(standing_window, list)
            and len(standing_window) == 2
        ):
            start_ms, end_ms = map(int, standing_window)
            if end_ms < start_ms:
                raise ValueError("standing_window_ms end must not precede its start")
            standing_frames = [
                (frame, output)
                for frame, output in zip(frames, outputs)
                if start_ms <= output.timestamp_ms <= end_ms
            ]
            raw_standing_jitter = _stddev([
                _mean_knee_flexion(frame) for frame, _ in standing_frames
            ])
            standing_values = [
                output.metrics.smoothed_knee_angle
                for _, output in standing_frames
                if start_ms <= output.timestamp_ms <= end_ms
            ]
            filtered_standing_jitter = _stddev(standing_values)
            print(
                "Standing jitter  : raw "
                + (
                    f"{raw_standing_jitter:.4f}"
                    if raw_standing_jitter is not None
                    else "n/a"
                )
                + " deg; EMA "
                + (
                    f"{filtered_standing_jitter:.4f}"
                    if filtered_standing_jitter is not None
                    else "n/a"
                )
                + " deg"
            )
        else:
            print("Standing jitter  : unavailable (ground truth has no standing_window_ms)")

    if len(smoothed_knee_angles) > 1:
        velocity_values = [
            output.metrics.vertical_velocity
            for output in outputs
            if math.isfinite(output.metrics.vertical_velocity)
        ]
        velocity_jitter = _stddev(velocity_values)
        print(
            "Vertical vel std : "
            + (
                f"{velocity_jitter:.4f} normalized-units/s"
                if velocity_jitter is not None
                else "unavailable (fewer than two valid frames)"
            )
        )
    all_events = [
        (out.frame_id, ev.event_type, ev.timestamp_ms, ev.metadata)
        for out in outputs
        for ev in out.events
    ]
    if all_events:
        print("Detected events  :")
        for frame_id, event_type, ts, meta in all_events:
            print(f"  - frame={frame_id} ts={ts}ms type={event_type} meta={meta}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run biomechanics streaming benchmark.")
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("data/recorded_session.jsonl"),
        help="Path to recorded MediaPipe JSONL trace",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        help="Optional independently annotated JSON used for event precision/recall",
    )
    parser.add_argument(
        "--event-tolerance-ms",
        type=int,
        default=500,
        help="Maximum timing difference for matching predicted and annotated events",
    )
    args = parser.parse_args()
    run_benchmark(args.trace, args.ground_truth, event_tolerance_ms=args.event_tolerance_ms)


if __name__ == "__main__":
    main()
