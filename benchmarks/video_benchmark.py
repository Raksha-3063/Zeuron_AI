"""Measure every stage while running the local video application pipeline."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path
from typing import TypedDict

from adapters.mediapipe_video_runner import (
    extract_frames_from_video,
    load_frames_jsonl,
    render_pose_frames,
    save_frames_jsonl,
)
from biomechanics.pipeline import PipelineManager


class LatencySummary(TypedDict):
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    mean_ms: float | None


class FrameProfile:
    def __init__(self) -> None:
        self.started_ns: dict[int, float] = {}
        self.end_to_end_ms: list[float] = []
        self.stage_samples: dict[str, list[float]] = {}
        self.memory_samples_bytes: list[dict[str, int]] = []
        self.max_pipeline_history_frames = 0

    def __call__(self, frame_id: int, stage: str, value: float) -> None:
        if stage == "pipeline_history_frames":
            self.max_pipeline_history_frames = max(
                self.max_pipeline_history_frames,
                int(value),
            )
            return
        if stage == "frame_start_ns":
            self.started_ns[frame_id] = value
            return
        if stage == "frame_end_ns":
            start_ns = self.started_ns.pop(frame_id, None)
            if start_ns is not None:
                self.end_to_end_ms.append((value - start_ns) / 1_000_000.0)
            if len(self.end_to_end_ms) % 30 == 0:
                self.memory_samples_bytes.append(
                    {
                        "completed_frames": len(self.end_to_end_ms),
                        "working_set_bytes": _working_set_bytes(),
                    }
                )
            return
        self.stage_samples.setdefault(stage, []).append(value)


def _working_set_bytes() -> int:
    if platform.system() == "Windows":
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        process_handle = kernel32.GetCurrentProcess()
        success = psapi.GetProcessMemoryInfo(
            process_handle,
            ctypes.byref(counters),
            counters.cb,
        )
        if not success:
            raise OSError("GetProcessMemoryInfo failed")
        return int(counters.WorkingSetSize)
    statm_path = Path("/proc/self/statm")
    if statm_path.is_file():
        resident_pages = int(statm_path.read_text(encoding="ascii").split()[1])
        return resident_pages * int(os.sysconf("SC_PAGE_SIZE"))
    import resource

    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(max_rss if platform.system() == "Darwin" else max_rss * 1024)


def _memory_measurement_description() -> str:
    if platform.system() == "Windows":
        return "Windows process working set sampled every 30 completed frames; includes Python and native MediaPipe/OpenCV resident memory"
    if Path("/proc/self/statm").is_file():
        return "Process resident set size sampled every 30 completed frames; includes Python and native MediaPipe/OpenCV memory"
    return "Process maximum resident set size sampled every 30 completed frames; includes Python and native MediaPipe/OpenCV memory"


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100.0 * len(ordered)))
    return ordered[rank - 1]


def _latency_summary(values: list[float]) -> LatencySummary:
    return {
        "p50_ms": _percentile(values, 50.0),
        "p95_ms": _percentile(values, 95.0),
        "p99_ms": _percentile(values, 99.0),
        "mean_ms": statistics.fmean(values) if values else None,
    }


def _format_ms(value: object) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{value:.3f}"


def _trace_counts(
    trace_path: Path,
    active_exercises: frozenset[str] | None = None,
) -> tuple[int, int, dict[str, int], dict[str, int]]:
    pipeline = PipelineManager(active_exercises=active_exercises)
    final_output = None
    event_counts = {"takeoffs": 0, "landings": 0}
    for frame in load_frames_jsonl(trace_path):
        final_output = pipeline.process_frame(frame)
        for event in final_output.events:
            if event.event_type == "takeoff":
                event_counts["takeoffs"] += 1
            elif event.event_type == "landing":
                event_counts["landings"] += 1
    if final_output is None:
        return 0, 0, {"bicep_curl": 0, "shoulder_press": 0}, event_counts
    return (
        final_output.squat_count,
        final_output.jump_count,
        final_output.exercise_counts,
        event_counts,
    )


def _write_markdown_report(report: dict[str, object], output_path: Path) -> None:
    stage_latency = report["stage_latency"]
    memory = report["memory"]
    counts = report["counts"]
    buffering = report["buffering"]
    assert isinstance(stage_latency, dict)
    assert (
        isinstance(memory, dict)
        and isinstance(counts, dict)
        and isinstance(buffering, dict)
    )
    active_exercises = set(report.get("active_upper_body_exercises", []))
    curl_count = (
        str(counts["bicep_curl"])
        if "bicep_curl" in active_exercises
        else "off"
    )
    shoulder_press_count = (
        str(counts["shoulder_press"])
        if "shoulder_press" in active_exercises
        else "off"
    )
    lines = [
        "# Recorded-Video Pipeline Benchmark",
        "",
        f"- Video: `{report['video']}`",
        f"- Source FPS: {report['source_fps']:.3f}",
        f"- Frames completed: {report['processed_frames']} / {report['expected_frames']}",
        f"- Unprocessed frame share: {report['unprocessed_percent']:.2f}%",
        f"- Effective end-to-end throughput: {report['effective_pipeline_fps']:.2f} FPS",
        f"- Total benchmark wall time: {report['overall_elapsed_s']:.3f} s",
        f"- Replayed squat/jump/bicep-curl/shoulder-press counts "
        f"(upper-body modes show off when not selected): "
        f"{counts['squats']} / {counts['jumps']} / "
        f"{curl_count} / {shoulder_press_count}",
        f"- Replayed jump event totals: "
        f"{counts.get('takeoffs', 'n/a')} takeoffs, "
        f"{counts.get('landings', 'n/a')} confirmed landings",
        "- These counts are detector predictions from pose-trace replay, not ground-truth labels.",
        "",
        "| Stage | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage, summary in stage_latency.items():
        assert isinstance(summary, dict)
        lines.append(
            f"| {stage} | {_format_ms(summary['p50_ms'])} | "
            f"{_format_ms(summary['p95_ms'])} | "
            f"{_format_ms(summary['p99_ms'])} | "
            f"{_format_ms(summary['mean_ms'])} |"
        )
    lines.extend(
        [
            "",
            f"- Memory sampling: {memory['measurement']}",
            f"- Initial working set: {memory['initial_working_set_bytes']} bytes",
            f"- Final working set: {memory['final_working_set_bytes']} bytes",
            f"- Peak sampled working set: {memory['peak_working_set_bytes']} bytes",
            "",
            f"- Maximum in-flight pose frames: {buffering['max_in_flight_pose_frames']}",
            f"- Maximum pipeline history observed: {buffering['max_pipeline_history_frames']} / "
            f"{buffering['pipeline_history_capacity_frames']} frames",
            "",
            "The application overlay's Core FPS is the reciprocal of "
            "`PipelineManager.process_frame` latency only. It excludes MediaPipe, "
            "video decoding, rendering, and trace output; use effective end-to-end "
            "throughput above for whole-pipeline speed.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_video_benchmark(
    video_path: Path,
    model_path: Path,
    *,
    trace_path: Path,
    render_path: Path,
    report_path: Path,
    active_exercises: frozenset[str] | None = None,
) -> dict[str, object]:
    import cv2

    metadata_capture = cv2.VideoCapture(str(video_path))
    if not metadata_capture.isOpened():
        metadata_capture.release()
        raise RuntimeError(f"Could not open video for benchmarking: {video_path}")
    try:
        source_fps = float(metadata_capture.get(cv2.CAP_PROP_FPS))
        expected_frames = int(metadata_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        metadata_capture.release()
    if not math.isfinite(source_fps) or source_fps <= 0.0:
        raise RuntimeError(f"Video has invalid frame rate: {video_path}")
    if expected_frames <= 0:
        raise RuntimeError(f"Video has invalid frame count: {video_path}")

    profile = FrameProfile()
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    render_path.parent.mkdir(parents=True, exist_ok=True)
    initial_working_set_bytes = _working_set_bytes()
    overall_started_ns = time.perf_counter_ns()
    frames = extract_frames_from_video(
        video_path,
        model_path,
        timing_callback=profile,
    )
    rendered_frames = render_pose_frames(
        video_path,
        frames,
        render_path,
        timing_callback=profile,
        active_exercises=active_exercises,
    )
    processed_frames = save_frames_jsonl(
        rendered_frames,
        trace_path,
        timing_callback=profile,
    )
    overall_elapsed_s = (time.perf_counter_ns() - overall_started_ns) / 1_000_000_000.0
    final_working_set_bytes = _working_set_bytes()

    squat_count, jump_count, upper_body_counts, jump_event_counts = _trace_counts(
        trace_path,
        active_exercises,
    )
    unprocessed_frames = max(0, expected_frames - processed_frames)
    report: dict[str, object] = {
        "video": str(video_path),
        "model": str(model_path),
        "source_fps": source_fps,
        "expected_frames": expected_frames,
        "processed_frames": processed_frames,
        "unprocessed_frames": unprocessed_frames,
        "unprocessed_percent": (
            100.0 * unprocessed_frames / expected_frames
            if expected_frames
            else None
        ),
        "effective_pipeline_fps": (
            processed_frames / overall_elapsed_s if overall_elapsed_s > 0 else None
        ),
        "overall_elapsed_s": overall_elapsed_s,
        "stage_latency": {
            **{
                stage: _latency_summary(samples)
                for stage, samples in sorted(profile.stage_samples.items())
            },
            "end_to_end": _latency_summary(profile.end_to_end_ms),
        },
        "memory": {
            "measurement": _memory_measurement_description(),
            "initial_working_set_bytes": initial_working_set_bytes,
            "final_working_set_bytes": final_working_set_bytes,
            "peak_working_set_bytes": max(
                [initial_working_set_bytes, final_working_set_bytes]
                + [
                    sample["working_set_bytes"]
                    for sample in profile.memory_samples_bytes
                ]
            ),
            "samples": profile.memory_samples_bytes,
        },
        "buffering": {
            "max_in_flight_pose_frames": 1,
            "pipeline_history_capacity_frames": 256,
            "max_pipeline_history_frames": profile.max_pipeline_history_frames,
        },
        "counts": {
            "squats": squat_count,
            "jumps": jump_count,
            **jump_event_counts,
            **upper_body_counts,
        },
        "active_upper_body_exercises": sorted(active_exercises or ()),
        "definitions": {
            "jump_count": "Cumulative completed jumps reported by PipelineManager after replaying the pose trace; not ground truth",
            "mediapipe_inference_ms": "detect_for_video call only, excluding image conversion and engine work",
            "biomechanics_ms": "PipelineManager.process_frame wall time",
            "render_ms": "resize, skeleton and table drawing, and video writer call; excludes inference, engine, and render-source decoding",
            "end_to_end_ms": "from first source decode start through pose inference, second source decode, engine, render/write, and trace JSONL write",
            "effective_pipeline_fps": "completed output frames divided by full benchmark wall time; includes MediaPipe, rendering, and trace writing",
            "unprocessed_percent": "source metadata frame count minus completed output records, divided by source metadata frame count",
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown_report(report, report_path.with_suffix(".md"))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark the complete local video-to-render pipeline."
    )
    parser.add_argument("--video", type=Path, default=Path("test/video_3.mp4"))
    parser.add_argument("--model", type=Path, default=Path("models/pose_landmarker_full.task"))
    parser.add_argument("--trace", type=Path, default=Path("data/video_3_benchmark.jsonl"))
    parser.add_argument(
        "--render",
        type=Path,
        default=Path("test/video_3_benchmark.mp4"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/video_3_benchmark.json"),
    )
    parser.add_argument(
        "--exercise",
        choices=("bicep_curl", "shoulder_press"),
        action="append",
        default=[],
        help="Enable an upper-body repetition detector during the benchmark",
    )
    args = parser.parse_args()
    report = run_video_benchmark(
        args.video,
        args.model,
        trace_path=args.trace,
        render_path=args.render,
        report_path=args.report,
        active_exercises=frozenset(args.exercise),
    )
    print(f"Source FPS            : {report['source_fps']:.3f}")
    print(
        f"Frames processed      : {report['processed_frames']} / "
        f"{report['expected_frames']}"
    )
    print(f"Unprocessed frames    : {report['unprocessed_percent']:.2f}%")
    print(f"Effective pipeline FPS: {report['effective_pipeline_fps']:.2f}")
    stage_latency = report["stage_latency"]
    assert isinstance(stage_latency, dict)
    for stage, latency in stage_latency.items():
        assert isinstance(latency, dict)
        print(
            f"{stage:23s}: p50={_format_ms(latency['p50_ms'])} ms, "
            f"p95={_format_ms(latency['p95_ms'])} ms, "
            f"p99={_format_ms(latency['p99_ms'])} ms"
        )
    memory = report["memory"]
    counts = report["counts"]
    assert isinstance(memory, dict) and isinstance(counts, dict)
    print(
        f"Process working set start/end/peak: "
        f"{memory['initial_working_set_bytes']} / "
        f"{memory['final_working_set_bytes']} / "
        f"{memory['peak_working_set_bytes']} bytes"
    )
    print(
        "Squats / jumps / curls / presses: "
        f"{counts['squats']} / {counts['jumps']} / "
        f"{counts['bicep_curl']} / {counts['shoulder_press']}"
    )
    print(f"JSON report           : {args.report}")
    print(f"Markdown report       : {args.report.with_suffix('.md')}")


if __name__ == "__main__":
    main()
