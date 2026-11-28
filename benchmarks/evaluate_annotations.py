"""Score engine events and angle samples against manually reviewed frame labels."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from functools import lru_cache
from pathlib import Path
from typing import Any

from adapters.mediapipe_video_runner import load_frames_jsonl
from biomechanics.models import PipelineOutput
from biomechanics.pipeline import PipelineManager


def _match_frames(
    predicted: list[int],
    expected: list[int],
    tolerance_frames: int,
) -> list[tuple[int, int]]:
    if tolerance_frames < 0:
        raise ValueError("tolerance_frames must be non-negative")
    predictions = tuple(sorted(predicted))
    references = tuple(sorted(expected))

    @lru_cache(maxsize=None)
    def best(i: int, j: int) -> tuple[tuple[int, int], ...]:
        if i >= len(predictions) or j >= len(references):
            return ()
        choices = [best(i + 1, j), best(i, j + 1)]
        if abs(predictions[i] - references[j]) <= tolerance_frames:
            choices.append(((i, j),) + best(i + 1, j + 1))
        return min(
            choices,
            key=lambda pairs: (
                -len(pairs),
                sum(abs(predictions[left] - references[right]) for left, right in pairs),
            ),
        )

    return [
        (predictions[i], references[j])
        for i, j in best(0, 0)
    ]


def _score_events(
    predicted: list[tuple[int, int]],
    expected_frames: list[int],
    timestamps_by_frame: dict[int, int],
    tolerance_frames: int,
) -> dict[str, int | float | None]:
    matches = _match_frames(
        [frame for frame, _ in predicted],
        expected_frames,
        tolerance_frames,
    )
    predicted_by_frame: dict[int, list[int]] = {}
    for frame, timestamp in predicted:
        predicted_by_frame.setdefault(frame, []).append(timestamp)
    delays_frames: list[int] = []
    delays_ms: list[int] = []
    for predicted_frame, expected_frame in matches:
        delays_frames.append(predicted_frame - expected_frame)
        predicted_timestamps = predicted_by_frame[predicted_frame]
        predicted_timestamp = predicted_timestamps.pop(0)
        reference_timestamp = timestamps_by_frame.get(expected_frame)
        if reference_timestamp is not None:
            delays_ms.append(predicted_timestamp - reference_timestamp)

    true_positives = len(matches)
    false_positives = len(predicted) - true_positives
    false_negatives = len(expected_frames) - true_positives
    precision = true_positives / len(predicted) if predicted else (1.0 if not expected_frames else 0.0)
    recall = true_positives / len(expected_frames) if expected_frames else (1.0 if not predicted else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_detection_delay_frames": statistics.fmean(delays_frames) if delays_frames else None,
        "mean_detection_delay_ms": statistics.fmean(delays_ms) if delays_ms else None,
        "mean_absolute_detection_delay_ms": (
            statistics.fmean(abs(value) for value in delays_ms) if delays_ms else None
        ),
    }


def _angle_errors(
    outputs: list[PipelineOutput],
    annotations: list[dict[str, Any]],
    tolerance_frames: int,
) -> dict[str, int | float | None]:
    errors: list[float] = []
    unmatched = 0
    for sample in annotations:
        frame_id = int(sample["frame"])
        joint = str(sample["joint"])
        reference = float(sample["angle_deg"])
        candidates = [
            output
            for output in outputs
            if abs(output.frame_id - frame_id) <= tolerance_frames
            and joint in output.joint_rom
        ]
        if not candidates or not math.isfinite(reference):
            unmatched += 1
            continue
        nearest = min(candidates, key=lambda output: abs(output.frame_id - frame_id))
        measured = nearest.joint_rom[joint].current_angle_deg
        if math.isfinite(measured):
            errors.append(abs(measured - reference))
        else:
            unmatched += 1
    return {
        "annotated_samples": len(annotations),
        "matched_samples": len(errors),
        "unmatched_samples": unmatched,
        "mae_deg": statistics.fmean(errors) if errors else None,
        "rmse_deg": math.sqrt(statistics.fmean(error * error for error in errors)) if errors else None,
        "maximum_absolute_error_deg": max(errors) if errors else None,
    }


def evaluate_annotations(
    trace_path: Path,
    annotation_path: Path,
    *,
    tolerance_frames: int = 3,
    active_exercises: frozenset[str] | None = None,
) -> dict[str, Any]:
    if tolerance_frames < 0:
        raise ValueError("tolerance_frames must be non-negative")
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    if not isinstance(annotations, dict) or annotations.get("schema_version") != 1:
        raise ValueError("Annotation file must be a version 1 JSON object")
    if annotations.get("reviewed") is not True or not annotations.get("reviewer"):
        return {
            "status": "unavailable",
            "reason": "Manual annotation file is not marked reviewed with a reviewer name.",
            "annotation_file": str(annotation_path),
            "trace_file": str(trace_path),
            "tolerance_frames": tolerance_frames,
        }
    if annotations.get("pending_annotations"):
        raise ValueError("Reviewed annotation files cannot contain pending event annotations")

    squat_annotations = annotations.get("squat_repetitions", [])
    jump_annotations = annotations.get("jump_repetitions", [])
    bicep_curl_annotations = annotations.get("bicep_curl_repetitions", [])
    shoulder_press_annotations = annotations.get("shoulder_press_repetitions", [])
    angle_annotations = annotations.get("angle_samples", [])
    for key, values in (
        ("squat_repetitions", squat_annotations),
        ("jump_repetitions", jump_annotations),
        ("bicep_curl_repetitions", bicep_curl_annotations),
        ("shoulder_press_repetitions", shoulder_press_annotations),
        ("angle_samples", angle_annotations),
    ):
        if not isinstance(values, list):
            raise ValueError(f"{key} must be an array")
    active_exercises = active_exercises or frozenset()
    supported_exercises = {"bicep_curl", "shoulder_press"}
    if active_exercises - supported_exercises:
        raise ValueError(
            f"Unsupported upper-body exercises: {sorted(active_exercises - supported_exercises)}"
        )
    if bicep_curl_annotations and "bicep_curl" not in active_exercises:
        raise ValueError("Enable --exercise bicep_curl to score curl annotations")
    if shoulder_press_annotations and "shoulder_press" not in active_exercises:
        raise ValueError("Enable --exercise shoulder_press to score press annotations")

    frames = load_frames_jsonl(trace_path)
    if not frames:
        raise ValueError(f"No pose frames found in trace: {trace_path}")
    pipeline = PipelineManager(active_exercises=active_exercises)
    outputs = [pipeline.process_frame(frame) for frame in frames]
    timestamps_by_frame = {frame.frame_id: frame.timestamp_ms for frame in frames}
    event_predictions: dict[str, list[tuple[int, int]]] = {}
    for output in outputs:
        for event in output.events:
            event_predictions.setdefault(event.event_type, []).append(
                (output.frame_id, event.timestamp_ms)
            )
    squat_frames = [int(item["end_frame"]) for item in squat_annotations]
    takeoff_frames = [int(item["takeoff_frame"]) for item in jump_annotations]
    landing_frames = [int(item["landing_frame"]) for item in jump_annotations]
    bicep_curl_frames = [
        int(item["end_frame"]) for item in bicep_curl_annotations
    ]
    shoulder_press_frames = [
        int(item["end_frame"]) for item in shoulder_press_annotations
    ]
    for frame_id in (
        squat_frames
        + takeoff_frames
        + landing_frames
        + bicep_curl_frames
        + shoulder_press_frames
    ):
        if frame_id not in timestamps_by_frame:
            raise ValueError(f"Annotation frame {frame_id} is absent from the pose trace")
    report: dict[str, Any] = {
        "status": "scored",
        "video_file": annotations.get("video_file"),
        "trace_file": str(trace_path),
        "annotation_file": str(annotation_path),
        "tolerance_frames": tolerance_frames,
        "active_upper_body_exercises": sorted(active_exercises),
        "squat_repetitions": _score_events(
            event_predictions.get("squat_rep", []),
            squat_frames,
            timestamps_by_frame,
            tolerance_frames,
        ),
        "jump_repetitions": _score_events(
            event_predictions.get("landing", []),
            landing_frames,
            timestamps_by_frame,
            tolerance_frames,
        ),
        "takeoffs": _score_events(
            event_predictions.get("takeoff", []),
            takeoff_frames,
            timestamps_by_frame,
            tolerance_frames,
        ),
        "landings": _score_events(
            event_predictions.get("landing", []),
            landing_frames,
            timestamps_by_frame,
            tolerance_frames,
        ),
        "joint_angle_error": _angle_errors(
            outputs,
            angle_annotations,
            tolerance_frames,
        ),
    }
    if "bicep_curl" in active_exercises:
        report["bicep_curl_repetitions"] = _score_events(
            event_predictions.get("bicep_curl_rep", []),
            bicep_curl_frames,
            timestamps_by_frame,
            tolerance_frames,
        )
    if "shoulder_press" in active_exercises:
        report["shoulder_press_repetitions"] = _score_events(
            event_predictions.get("shoulder_press_rep", []),
            shoulder_press_frames,
            timestamps_by_frame,
            tolerance_frames,
        )
    return report


def _write_report(report: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# Manual Ground-Truth Evaluation", ""]
    if report["status"] == "unavailable":
        lines.extend(
            [
                "**Accuracy is unavailable:** " + str(report["reason"]),
                "",
                "No engine prediction was used as a reference label.",
            ]
        )
    else:
        lines.extend(
            [
                f"- Video: `{report['video_file']}`",
                f"- Event matching tolerance: ±{report['tolerance_frames']} frames",
                "- Matching: one-to-one, maximizing matched event count, then minimizing total frame error.",
                "- Detection delay is predicted frame/timestamp minus the manually annotated frame/timestamp.",
                "",
                "| Event | TP | FP | FN | Precision | Recall | F1 | Mean delay (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name in (
            "squat_repetitions",
            "jump_repetitions",
            "bicep_curl_repetitions",
            "shoulder_press_repetitions",
            "takeoffs",
            "landings",
        ):
            if name not in report:
                continue
            result = report[name]
            lines.append(
                f"| {name.replace('_', ' ')} | {result['true_positives']} | "
                f"{result['false_positives']} | {result['false_negatives']} | "
                f"{result['precision']:.3f} | {result['recall']:.3f} | "
                f"{result['f1']:.3f} | {result['mean_detection_delay_ms']} |"
            )
        angles = report["joint_angle_error"]
        lines.extend(
            [
                "",
                "## Joint-angle validation",
                "",
                f"- Reference samples: {angles['annotated_samples']}",
                f"- Matched / unmatched: {angles['matched_samples']} / {angles['unmatched_samples']}",
                f"- MAE: {angles['mae_deg']}",
                f"- RMSE: {angles['rmse_deg']}",
                f"- Maximum absolute error: {angles['maximum_absolute_error_deg']}",
            ]
        )
    output_path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--tolerance-frames", type=int, default=3)
    parser.add_argument(
        "--exercise",
        choices=("bicep_curl", "shoulder_press"),
        action="append",
        default=[],
        help="Enable matching upper-body detector during evaluation",
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_annotations(
        args.trace,
        args.annotations,
        tolerance_frames=args.tolerance_frames,
        active_exercises=frozenset(args.exercise),
    )
    _write_report(report, args.report)
    print(f"Evaluation status: {report['status']}")
    print(f"JSON report      : {args.report}")
    print(f"Markdown report  : {args.report.with_suffix('.md')}")


if __name__ == "__main__":
    main()
