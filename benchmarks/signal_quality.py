"""Compare raw and timestamp-EMA signals on a recorded pose trace."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import TypedDict

from adapters.mediapipe_video_runner import load_frames_jsonl
from biomechanics.angle_calculator import compute_pose_joint_angles
from biomechanics.models import Landmark, PoseFrame
from biomechanics.smoothing import TimestampEMAFilter


class SignalComparison(TypedDict):
    name: str
    unit: str
    raw_jitter_rms: float | None
    smoothed_jitter_rms: float | None
    improvement_percent: float | None
    lag_ms: float | None
    lag_correlation: float | None


def _rms_frame_step(values: list[float]) -> float | None:
    differences = [
        current - previous
        for previous, current in zip(values, values[1:])
        if math.isfinite(previous) and math.isfinite(current)
    ]
    if not differences:
        return None
    return math.sqrt(statistics.fmean(value * value for value in differences))


def _lag_estimate(
    timestamps_ms: list[int],
    raw: list[float],
    smoothed: list[float],
    *,
    maximum_lag_samples: int = 12,
) -> tuple[float | None, float | None]:
    best_correlation = -math.inf
    best_lag_ms: float | None = None
    for shift in range(-maximum_lag_samples, maximum_lag_samples + 1):
        pairs = [
            (raw[index], smoothed[index + shift], timestamps_ms[index + shift] - timestamps_ms[index])
            for index in range(len(raw))
            if 0 <= index + shift < len(smoothed)
            and math.isfinite(raw[index])
            and math.isfinite(smoothed[index + shift])
        ]
        if len(pairs) < 3:
            continue
        raw_mean = statistics.fmean(pair[0] for pair in pairs)
        smoothed_mean = statistics.fmean(pair[1] for pair in pairs)
        covariance = sum(
            (raw_value - raw_mean) * (smooth_value - smoothed_mean)
            for raw_value, smooth_value, _ in pairs
        )
        raw_variance = sum((raw_value - raw_mean) ** 2 for raw_value, _, _ in pairs)
        smooth_variance = sum(
            (smooth_value - smoothed_mean) ** 2 for _, smooth_value, _ in pairs
        )
        denominator = math.sqrt(raw_variance * smooth_variance)
        if denominator <= 0.0:
            continue
        correlation = covariance / denominator
        if correlation > best_correlation:
            best_correlation = correlation
            best_lag_ms = statistics.fmean(pair[2] for pair in pairs)
    if best_lag_ms is None:
        return None, None
    return best_lag_ms, best_correlation


def _smoothed_signal(
    frames: list[PoseFrame],
    values: list[float],
    time_constant_ms: float,
) -> list[float]:
    filter_ = TimestampEMAFilter(time_constant_ms=time_constant_ms)
    return [
        filter_.update(value, frame.timestamp_ms)
        for frame, value in zip(frames, values)
    ]


def _compare_signal(
    name: str,
    timestamps_ms: list[int],
    raw: list[float],
    smoothed: list[float],
) -> SignalComparison:
    raw_jitter = _rms_frame_step(raw)
    smoothed_jitter = _rms_frame_step(smoothed)
    improvement = (
        100.0 * (raw_jitter - smoothed_jitter) / raw_jitter
        if raw_jitter is not None and raw_jitter > 0.0 and smoothed_jitter is not None
        else None
    )
    lag_ms, correlation = _lag_estimate(timestamps_ms, raw, smoothed)
    return {
        "name": name,
        "unit": "normalized_image_coordinate" if name.startswith("image_landmark_") else "degrees",
        "raw_jitter_rms": raw_jitter,
        "smoothed_jitter_rms": smoothed_jitter,
        "improvement_percent": improvement,
        "lag_ms": lag_ms,
        "lag_correlation": correlation,
    }


def _reference_segment_results(
    frames: list[PoseFrame],
    values_by_name: dict[str, list[float]],
    segments: list[dict[str, object]],
    time_constant_ms: float,
) -> list[dict[str, object]]:
    reports: list[dict[str, object]] = []
    for segment in segments:
        start = int(segment["start_frame"])
        end = int(segment["end_frame"])
        if end < start:
            raise ValueError("reference segment end_frame must not precede start_frame")
        indices = [
            index
            for index, frame in enumerate(frames)
            if start <= frame.frame_id <= end
        ]
        if len(indices) < 2:
            reports.append(
                {
                    "label": segment.get("label", "unspecified"),
                    "start_frame": start,
                    "end_frame": end,
                    "frame_count": len(indices),
                    "status": "unavailable",
                }
            )
            continue
        times = [frames[index].timestamp_ms for index in indices]
        angle_results: list[SignalComparison] = []
        landmark_results: list[SignalComparison] = []
        for name, values in values_by_name.items():
            smoothed = _smoothed_signal(frames, values, time_constant_ms)
            result = _compare_signal(
                name,
                times,
                [values[index] for index in indices],
                [smoothed[index] for index in indices],
            )
            (landmark_results if name.startswith("image_landmark_") else angle_results).append(result)

        def median_value(results: list[SignalComparison], key: str) -> float | None:
            values = [
                float(result[key])
                for result in results
                if result[key] is not None
            ]
            return statistics.median(values) if values else None

        reports.append(
            {
                "label": segment.get("label", "unspecified"),
                "start_frame": start,
                "end_frame": end,
                "frame_count": len(indices),
                "status": "measured",
                "angle_raw_jitter_rms_median": median_value(angle_results, "raw_jitter_rms"),
                "angle_smoothed_jitter_rms_median": median_value(angle_results, "smoothed_jitter_rms"),
                "landmark_raw_jitter_rms_median": median_value(landmark_results, "raw_jitter_rms"),
                "landmark_smoothed_jitter_rms_median": median_value(landmark_results, "smoothed_jitter_rms"),
                "angle_lag_ms_median": median_value(angle_results, "lag_ms"),
                "landmark_lag_ms_median": median_value(landmark_results, "lag_ms"),
            }
        )
    return reports


def _missing_recovery_summary(frames: list[PoseFrame]) -> dict[str, int | float | None]:
    recovery_ms: list[int] = []
    missing_observations = 0
    recovered_runs = 0
    unrecovered_runs = 0
    longest_dropout_ms = 0
    for index in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        gap_start: int | None = None
        for frame in frames:
            point = frame.landmarks[index] if index < len(frame.landmarks) else None
            valid = (
                point is not None
                and all(math.isfinite(value) for value in (point.x, point.y))
                and math.isfinite(point.visibility)
                and math.isfinite(point.presence)
                and point.visibility >= 0.3
                and point.presence >= 0.3
            )
            if valid and gap_start is not None:
                dropout_ms = frame.timestamp_ms - gap_start
                recovery_ms.append(dropout_ms)
                longest_dropout_ms = max(longest_dropout_ms, dropout_ms)
                recovered_runs += 1
                gap_start = None
            elif not valid:
                missing_observations += 1
                if gap_start is None:
                    gap_start = frame.timestamp_ms
        if gap_start is not None:
            unrecovered_runs += 1
            longest_dropout_ms = max(
                longest_dropout_ms,
                frames[-1].timestamp_ms - gap_start,
            )
    return {
        "missing_observations": missing_observations,
        "recovered_dropout_runs": recovered_runs,
        "unrecovered_dropout_runs": unrecovered_runs,
        "longest_dropout_ms": longest_dropout_ms,
        "median_recovery_ms": statistics.median(recovery_ms) if recovery_ms else None,
    }


def analyze_trace(
    frames: list[PoseFrame],
    *,
    time_constants_ms: tuple[float, ...] = (20.0, 40.0, 80.0, 120.0, 160.0),
    selected_time_constant_ms: float = 40.0,
    reference_segments: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    if len(frames) < 2:
        raise ValueError("At least two pose frames are required for signal analysis")
    if selected_time_constant_ms not in time_constants_ms:
        raise ValueError("selected_time_constant_ms must be included in time_constants_ms")
    timestamps_ms = [frame.timestamp_ms for frame in frames]
    angles_by_frame = [compute_pose_joint_angles(frame) for frame in frames]
    joint_names = sorted(
        {name for angles in angles_by_frame for name in angles}
    )
    joint_values = {
        name: [angles.get(name, math.nan) for angles in angles_by_frame]
        for name in joint_names
    }
    landmark_values: dict[str, list[float]] = {}
    for frame in frames:
        for landmark_index in (23, 24, 25, 26, 27, 28):
            for axis in ("x", "y"):
                name = f"image_landmark_{landmark_index}_{axis}"
                landmark_values.setdefault(name, [])
                if landmark_index < len(frame.landmarks):
                    point: Landmark = frame.landmarks[landmark_index]
                    coordinate = getattr(point, axis)
                    landmark_values[name].append(
                        coordinate if math.isfinite(coordinate) else math.nan
                    )
                else:
                    landmark_values[name].append(math.nan)

    sweep: list[dict[str, object]] = []
    selected_comparisons: list[SignalComparison] = []
    for time_constant_ms in time_constants_ms:
        angle_comparisons = [
            _compare_signal(
                name,
                timestamps_ms,
                values,
                _smoothed_signal(frames, values, time_constant_ms),
            )
            for name, values in sorted(joint_values.items())
        ]
        landmark_comparisons = [
            _compare_signal(
                name,
                timestamps_ms,
                values,
                _smoothed_signal(frames, values, time_constant_ms),
            )
            for name, values in sorted(landmark_values.items())
        ]
        angle_improvements = [
            item["improvement_percent"]
            for item in angle_comparisons
            if item["improvement_percent"] is not None
        ]
        landmark_improvements = [
            item["improvement_percent"]
            for item in landmark_comparisons
            if item["improvement_percent"] is not None
        ]
        angle_lags = [
            item["lag_ms"]
            for item in angle_comparisons
            if item["lag_ms"] is not None
        ]
        landmark_lags = [
            item["lag_ms"]
            for item in landmark_comparisons
            if item["lag_ms"] is not None
        ]
        sweep.append(
            {
                "time_constant_ms": time_constant_ms,
                "median_sample_alpha": 1.0
                - math.exp(
                    -statistics.median(
                        current - previous
                        for previous, current in zip(timestamps_ms, timestamps_ms[1:])
                    )
                    / time_constant_ms
                ),
                "angle_median_jitter_improvement_percent": (
                    statistics.median(angle_improvements) if angle_improvements else None
                ),
                "angle_median_lag_ms": statistics.median(angle_lags) if angle_lags else None,
                "landmark_median_jitter_improvement_percent": (
                    statistics.median(landmark_improvements)
                    if landmark_improvements
                    else None
                ),
                "landmark_median_lag_ms": (
                    statistics.median(landmark_lags) if landmark_lags else None
                ),
            }
        )
        if time_constant_ms == selected_time_constant_ms:
            selected_comparisons = angle_comparisons + landmark_comparisons

    return {
        "frame_count": len(frames),
        "duration_ms": timestamps_ms[-1] - timestamps_ms[0],
        "median_frame_interval_ms": statistics.median(
            current - previous
            for previous, current in zip(timestamps_ms, timestamps_ms[1:])
        ),
        "selected_time_constant_ms": selected_time_constant_ms,
        "smoothing_sweep": sweep,
        "selected_signal_comparisons": selected_comparisons,
        "reference_segment_results": _reference_segment_results(
            frames,
            {**joint_values, **landmark_values},
            reference_segments or [],
            selected_time_constant_ms,
        ),
        "missing_landmark_recovery": _missing_recovery_summary(frames),
        "method": {
            "jitter": "RMS of consecutive valid sample differences; includes real movement and tracking noise, not isolated sensor noise",
            "lag": "time shift with maximum raw-vs-EMA cross-correlation over +/-12 samples; estimate against raw signal, not ground truth",
            "missing_values": "non-finite samples hold the previous EMA output and are omitted from raw adjacent-pair jitter",
        },
    }


def _format(value: object, suffix: str = "") -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{value:.2f}{suffix}"


def write_report(report: dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path = output_path.with_suffix(".md")
    sweep = report["smoothing_sweep"]
    comparisons = report["selected_signal_comparisons"]
    assert isinstance(sweep, list) and isinstance(comparisons, list)
    lines = [
        "# Recorded-Trace Signal Quality",
        "",
        f"- Frames: {report['frame_count']}",
        f"- Duration: {_format(report['duration_ms'], ' ms')}",
        f"- Median frame interval: {_format(report['median_frame_interval_ms'], ' ms')}",
        f"- Selected time constant: {_format(report['selected_time_constant_ms'], ' ms')}",
        "",
        "Jitter is RMS consecutive-sample change. It combines real movement and tracking noise, so it is a comparative signal-change proxy rather than isolated measurement noise. Lag is cross-correlation delay relative to raw measurements, not ground-truth delay.",
        "",
        "## EMA sweep",
        "",
        "| Time constant (ms) | Median sample alpha | Angle median jitter improvement (%) | Angle median lag (ms) | Landmark median jitter improvement (%) | Landmark median lag (ms) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for item in sweep:
        assert isinstance(item, dict)
        lines.append(
            "| "
            + " | ".join(
                (
                    _format(item["time_constant_ms"]),
                    _format(item["median_sample_alpha"]),
                    _format(item["angle_median_jitter_improvement_percent"]),
                    _format(item["angle_median_lag_ms"]),
                    _format(item["landmark_median_jitter_improvement_percent"]),
                    _format(item["landmark_median_lag_ms"]),
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            f"## Per-signal results at {report['selected_time_constant_ms']} ms",
            "",
            "| Signal | Unit | Raw jitter RMS | EMA jitter RMS | Improvement (%) | Lag (ms) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for item in comparisons:
        assert isinstance(item, dict)
        lines.append(
            f"| {item['name']} | {item['unit']} | {_format(item['raw_jitter_rms'])} | "
            f"{_format(item['smoothed_jitter_rms'])} | "
            f"{_format(item['improvement_percent'])} | {_format(item['lag_ms'])} |"
        )
    segments = report["reference_segment_results"]
    assert isinstance(segments, list)
    lines.extend(["", "## Manually labeled stationary/moving segments", ""])
    if not segments:
        lines.append(
            "Unavailable: annotate stationary_segments and moving_segments in a reviewed label file."
        )
    for segment in segments:
        assert isinstance(segment, dict)
        lines.append(
            f"- {segment['label']} frames {segment['start_frame']}-{segment['end_frame']}: "
            f"{segment['status']}; frames={segment['frame_count']}; "
            f"angle jitter raw/EMA={_format(segment.get('angle_raw_jitter_rms_median'))}/"
            f"{_format(segment.get('angle_smoothed_jitter_rms_median'))}; "
            f"landmark jitter raw/EMA={_format(segment.get('landmark_raw_jitter_rms_median'))}/"
            f"{_format(segment.get('landmark_smoothed_jitter_rms_median'))}; "
            f"median lag angle/landmark={_format(segment.get('angle_lag_ms_median'), ' ms')}/"
            f"{_format(segment.get('landmark_lag_ms_median'), ' ms')}"
        )
    recovery = report["missing_landmark_recovery"]
    assert isinstance(recovery, dict)
    lines.extend(
        [
            "",
            "## Missing-landmark recovery",
            "",
            f"- Missing observations (key landmarks): {recovery['missing_observations']}",
            f"- Dropout runs that recovered: {recovery['recovered_dropout_runs']}",
            f"- Dropout runs still missing at clip end: {recovery['unrecovered_dropout_runs']}",
            f"- Longest observed dropout: {_format(recovery['longest_dropout_ms'], ' ms')}",
            f"- Median dropout-to-reappearance time: {_format(recovery['median_recovery_ms'], ' ms')}",
            "",
            "## Limitations",
            "",
            "- The trace contains no independently annotated static windows or angle references.",
            "- Whole-trace jitter includes deliberate movement; do not interpret this as landmark accuracy.",
            "- A camera angle, subject occlusion, or pose-estimation error can dominate the measured signal.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure recorded-trace EMA jitter and lag across time constants."
    )
    parser.add_argument("--trace", type=Path, default=Path("data/video_3_session.jsonl"))
    parser.add_argument("--annotations", type=Path)
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("data/video_3_signal_quality.json"),
    )
    args = parser.parse_args()
    segments: list[dict[str, object]] = []
    if args.annotations is not None:
        annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
        if annotations.get("reviewed") is True:
            segments = list(annotations.get("stationary_segments", [])) + list(
                annotations.get("moving_segments", [])
            )
    report = analyze_trace(
        load_frames_jsonl(args.trace),
        reference_segments=segments,
    )
    write_report(report, args.json)
    print(f"Frames analyzed : {report['frame_count']}")
    print(f"Signal report   : {args.json.with_suffix('.md')}")
    print(f"Structured data : {args.json}")


if __name__ == "__main__":
    main()
