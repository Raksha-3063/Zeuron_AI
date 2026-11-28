"""Replay saved pose traces and export a comparable three-video summary."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import TypedDict

from adapters.mediapipe_video_runner import load_frames_jsonl, render_pose_frames
from biomechanics.models import PipelineOutput
from biomechanics.pipeline import PipelineManager


class VideoSummary(TypedDict):
    video: str
    trace: str
    frames: int
    tracked_frames: int
    tracking_lost_frames: int
    squat_count: int
    jump_count: int
    squat_phase_at_end: str
    maximum_hip_flexion_deg: float | None
    maximum_knee_flexion_deg: float | None
    left_knee_rom_deg: float | None
    right_knee_rom_deg: float | None
    last_jump_flight_time_ms: float | None
    last_jump_estimated_height_m: float | None
    engine_latency_p50_ms: float | None
    engine_latency_p95_ms: float | None
    engine_latency_p99_ms: float | None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        round((percentile / 100.0) * (len(ordered) - 1)),
    )
    return ordered[index]


def summarize_trace(trace_path: Path) -> VideoSummary:
    frames = load_frames_jsonl(trace_path)
    pipeline = PipelineManager()
    outputs: list[PipelineOutput] = [
        pipeline.process_frame(frame) for frame in frames
    ]
    final = outputs[-1] if outputs else None
    valid_outputs = [output for output in outputs if output.confidence > 0.0]
    last_tracked = valid_outputs[-1] if valid_outputs else None
    latency = [
        output.metrics.processing_latency_ms
        for output in outputs
        if math.isfinite(output.metrics.processing_latency_ms)
    ]
    final_joint_rom = last_tracked.joint_rom if last_tracked is not None else {}
    final_jump = last_tracked.jump if last_tracked is not None else None
    maximum_hip_flexion = max(
        (
            output.squat.maximum_hip_flexion_deg
            for output in valid_outputs
        ),
        default=None,
    )
    maximum_knee_flexion = max(
        (
            output.squat.maximum_knee_flexion_deg
            for output in valid_outputs
        ),
        default=None,
    )

    def rom_range(name: str) -> float | None:
        metric = final_joint_rom.get(name)
        return metric.range_of_motion_deg if metric is not None else None

    completed_jumps = final.jump_count if final is not None else 0
    return {
        "video": trace_path.stem.removesuffix("_session"),
        "trace": str(trace_path),
        "frames": len(frames),
        "tracked_frames": len(valid_outputs),
        "tracking_lost_frames": len(frames) - len(valid_outputs),
        "squat_count": final.squat_count if final is not None else 0,
        "jump_count": final.jump_count if final is not None else 0,
        "squat_phase_at_end": final.squat.state if final is not None else "unknown",
        "maximum_hip_flexion_deg": maximum_hip_flexion,
        "maximum_knee_flexion_deg": maximum_knee_flexion,
        "left_knee_rom_deg": rom_range("left_knee"),
        "right_knee_rom_deg": rom_range("right_knee"),
        "last_jump_flight_time_ms": (
            final_jump.flight_time_ms
            if final_jump is not None and completed_jumps
            else None
        ),
        "last_jump_estimated_height_m": (
            final_jump.estimated_height_m
            if final_jump is not None and completed_jumps
            else None
        ),
        "engine_latency_p50_ms": _percentile(latency, 50),
        "engine_latency_p95_ms": _percentile(latency, 95),
        "engine_latency_p99_ms": _percentile(latency, 99),
    }


def _display_value(value: object, *, precision: int = 1) -> str:
    if value is None:
        return "--"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "--"
        return f"{value:.{precision}f}"
    return str(value)


def _write_markdown(rows: list[VideoSummary], output_path: Path) -> None:
    columns = [
        ("Video", "video"),
        ("Frames", "frames"),
        ("Tracked", "tracked_frames"),
        ("Squats", "squat_count"),
        ("Jumps", "jump_count"),
        ("Squat phase", "squat_phase_at_end"),
        ("Max hip flex (deg)", "maximum_hip_flexion_deg"),
        ("Max knee flex (deg)", "maximum_knee_flexion_deg"),
        ("L knee ROM (deg)", "left_knee_rom_deg"),
        ("R knee ROM (deg)", "right_knee_rom_deg"),
        ("Last flight (ms)", "last_jump_flight_time_ms"),
        ("Last height est. (m)", "last_jump_estimated_height_m"),
        ("Engine p95 (ms)", "engine_latency_p95_ms"),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        file.write("# Video Metrics Summary\n\n")
        file.write(
            "Values are engine estimates from saved pose traces. "
            "Jump height is flight-time estimated; latency excludes inference, "
            "video I/O, and rendering. No independent ground truth is included.\n\n"
        )
        file.write("| " + " | ".join(title for title, _ in columns) + " |\n")
        file.write("| " + " | ".join("---" for _ in columns) + " |\n")
        for row in rows:
            values = []
            for _, key in columns:
                precision = 3 if key.endswith("_m") else (
                    2 if key.endswith("_ms") else 1
                )
                values.append(_display_value(row.get(key), precision=precision))
            file.write("| " + " | ".join(values) + " |\n")


def write_summary(
    rows: list[VideoSummary],
    *,
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "video_summary.json"
    csv_path = output_dir / "video_summary.csv"
    markdown_path = output_dir / "video_summary.md"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2, allow_nan=False)
        file.write("\n")

    columns = list(rows[0]) if rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    _write_markdown(rows, markdown_path)
    return csv_path, json_path, markdown_path


def summarize_videos(
    traces: list[Path],
    *,
    video_dir: Path,
    output_dir: Path,
    render: bool,
) -> list[VideoSummary]:
    rows: list[VideoSummary] = []
    for trace_path in traces:
        if not trace_path.is_file():
            raise FileNotFoundError(f"Pose trace not found: {trace_path}")
        row = summarize_trace(trace_path)
        rows.append(row)
        if render:
            video_path = video_dir / f"{row['video']}.mp4"
            if not video_path.is_file():
                raise FileNotFoundError(f"Source video not found: {video_path}")
            output_path = video_dir / f"{row['video']}_measured.mp4"
            frame_count = sum(
                1
                for _ in render_pose_frames(
                    video_path,
                    iter(load_frames_jsonl(trace_path)),
                    output_path,
                )
            )
            if frame_count != row["frames"]:
                raise RuntimeError(
                    f"Rendered {frame_count} frames from {trace_path}, "
                    f"but the trace contains {row['frames']}"
                )
    write_summary(rows, output_dir=output_dir)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render and summarize all three saved video pose traces."
    )
    parser.add_argument(
        "--traces",
        nargs="+",
        type=Path,
        default=[
            Path("data/video_1_session.jsonl"),
            Path("data/video_2_session.jsonl"),
            Path("data/video_3_session.jsonl"),
        ],
        help="Pose JSONL traces to summarize",
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=Path("test"),
        help="Directory containing the matching source MP4 files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory for CSV, JSON, and Markdown summary files",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Only write the tabular summaries; do not regenerate annotated videos",
    )
    args = parser.parse_args()

    rows = summarize_videos(
        args.traces,
        video_dir=args.video_dir,
        output_dir=args.output_dir,
        render=not args.no_render,
    )
    for row in rows:
        print(
            f"{row['video']}: frames={row['frames']}, "
            f"squats={row['squat_count']}, jumps={row['jump_count']}"
        )
    print(f"CSV: {args.output_dir / 'video_summary.csv'}")
    print(f"JSON: {args.output_dir / 'video_summary.json'}")
    print(f"Table: {args.output_dir / 'video_summary.md'}")


if __name__ == "__main__":
    main()
