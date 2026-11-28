"""Combine per-video full-pipeline benchmark JSON reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_summary(report_paths: list[Path]) -> dict[str, Any]:
    videos: list[dict[str, Any]] = []
    for path in report_paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        stages = report["stage_latency"]
        memory = report["memory"]
        buffering = report["buffering"]
        videos.append(
            {
                "video": Path(report["video"]).stem,
                "report_file": str(path),
                "source_fps": report["source_fps"],
                "processed_frames": report["processed_frames"],
                "expected_frames": report["expected_frames"],
                "dropped_frames": report["unprocessed_frames"],
                "unprocessed_percent": report["unprocessed_percent"],
                "effective_offline_fps": report["effective_pipeline_fps"],
                "inference_p95_ms": stages["mediapipe_inference_ms"]["p95_ms"],
                "biomechanics_p95_ms": stages["biomechanics_ms"]["p95_ms"],
                "rendering_p95_ms": stages["render_ms"]["p95_ms"],
                "end_to_end_p50_ms": stages["end_to_end"]["p50_ms"],
                "end_to_end_p95_ms": stages["end_to_end"]["p95_ms"],
                "end_to_end_p99_ms": stages["end_to_end"]["p99_ms"],
                "peak_sampled_working_set_bytes": memory["peak_working_set_bytes"],
                "max_in_flight_pose_frames": buffering["max_in_flight_pose_frames"],
                "max_pipeline_history_frames": buffering["max_pipeline_history_frames"],
                "pipeline_history_capacity_frames": buffering[
                    "pipeline_history_capacity_frames"
                ],
                "squat_count": report["counts"]["squats"],
                "jump_count": report["counts"]["jumps"],
                "takeoff_count": report["counts"].get("takeoffs"),
                "landing_count": report["counts"].get("landings"),
                "bicep_curl_count": report["counts"]["bicep_curl"],
                "shoulder_press_count": report["counts"]["shoulder_press"],
                "active_upper_body_exercises": report.get(
                    "active_upper_body_exercises", []
                ),
            }
        )
    return {
        "measurement_mode": "offline, unpaced file processing",
        "videos": videos,
        "caveat": (
            "Effective FPS is offline throughput and is not a real-time camera "
            "performance guarantee. Memory peak is sampled, not continuously "
            "traced. Upper-body counts show off when their detector was not enabled."
        ),
    }


def write_summary(summary: dict[str, Any], json_path: Path, markdown_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Multi-Video Full-Pipeline Benchmark",
        "",
        f"- Mode: {summary['measurement_mode']}",
        f"- Note: {summary['caveat']}",
        "",
        "| Video | Frames | Dropped | Squats/Jumps/Curls/Presses | Takeoffs/Landings | Source FPS | Offline FPS | Inference p95 (ms) | Engine p95 (ms) | Render p95 (ms) | E2E p50/p95/p99 (ms) | Peak working set (bytes) | Max in-flight | Pipeline history |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for item in summary["videos"]:
        lines.append(
            f"| {item['video']} | {item['processed_frames']}/{item['expected_frames']} | "
            f"{item['dropped_frames']} ({item['unprocessed_percent']:.2f}%) | "
            f"{item['squat_count']}/{item['jump_count']}/"
            f"{item['bicep_curl_count'] if 'bicep_curl' in item['active_upper_body_exercises'] else 'off'}/"
            f"{item['shoulder_press_count'] if 'shoulder_press' in item['active_upper_body_exercises'] else 'off'} | "
            f"{item['takeoff_count'] if item['takeoff_count'] is not None else 'n/a'}/"
            f"{item['landing_count'] if item['landing_count'] is not None else 'n/a'} | "
            f"{item['source_fps']:.3f} | {item['effective_offline_fps']:.2f} | "
            f"{item['inference_p95_ms']:.3f} | {item['biomechanics_p95_ms']:.3f} | "
            f"{item['rendering_p95_ms']:.3f} | {item['end_to_end_p50_ms']:.3f}/"
            f"{item['end_to_end_p95_ms']:.3f}/{item['end_to_end_p99_ms']:.3f} | "
            f"{item['peak_sampled_working_set_bytes']} | "
            f"{item['max_in_flight_pose_frames']} | "
            f"{item['max_pipeline_history_frames']}/"
            f"{item['pipeline_history_capacity_frames']} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports",
        type=Path,
        nargs="+",
        default=[
            Path("data/video_1_benchmark.json"),
            Path("data/video_2_benchmark.json"),
            Path("data/video_3_benchmark.json"),
            Path("data/video_4_benchmark.json"),
        ],
    )
    parser.add_argument("--json", type=Path, default=Path("data/video_benchmark_summary.json"))
    parser.add_argument(
        "--markdown",
        type=Path,
        default=Path("data/video_benchmark_summary.md"),
    )
    args = parser.parse_args()
    summary = build_summary(args.reports)
    write_summary(summary, args.json, args.markdown)
    print(f"Combined report: {args.markdown}")


if __name__ == "__main__":
    main()
