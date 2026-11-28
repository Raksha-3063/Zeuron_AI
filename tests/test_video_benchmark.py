from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.video_benchmark import FrameProfile, _latency_summary, _percentile
from benchmarks.summarize_video_benchmarks import build_summary, write_summary


class VideoBenchmarkTests(unittest.TestCase):
    def test_latency_percentiles_use_nearest_rank(self) -> None:
        values = [float(value) for value in range(1, 101)]
        self.assertEqual(_percentile(values, 50), 50.0)
        self.assertEqual(_percentile(values, 95), 95.0)
        self.assertEqual(_percentile(values, 99), 99.0)
        self.assertIsNone(_latency_summary([])["p50_ms"])

    def test_frame_profile_separates_stage_samples_from_end_to_end(self) -> None:
        profile = FrameProfile()
        profile(4, "frame_start_ns", 1_000_000.0)
        profile(4, "mediapipe_inference_ms", 10.0)
        profile(4, "frame_end_ns", 13_000_000.0)
        self.assertEqual(profile.stage_samples["mediapipe_inference_ms"], [10.0])
        self.assertEqual(profile.end_to_end_ms, [12.0])
        profile(4, "pipeline_history_frames", 4.0)
        profile(5, "pipeline_history_frames", 3.0)
        self.assertEqual(profile.max_pipeline_history_frames, 4)

    def test_memory_is_sampled_after_completed_frames(self) -> None:
        profile = FrameProfile()
        with patch(
            "benchmarks.video_benchmark._working_set_bytes",
            return_value=2048,
        ):
            for frame_id in range(30):
                profile(frame_id, "frame_start_ns", frame_id * 1_000_000.0)
                profile(frame_id, "frame_end_ns", frame_id * 1_000_000.0 + 100.0)
        self.assertEqual(
            profile.memory_samples_bytes,
            [{"completed_frames": 30, "working_set_bytes": 2048}],
        )

    def test_summary_marks_unselected_upper_body_modes_as_off(self) -> None:
        report = {
            "video": "test/video_3.mp4",
            "source_fps": 28.9,
            "processed_frames": 343,
            "expected_frames": 343,
            "unprocessed_frames": 0,
            "unprocessed_percent": 0.0,
            "effective_pipeline_fps": 8.8,
            "stage_latency": {
                "mediapipe_inference_ms": {"p95_ms": 100.0},
                "biomechanics_ms": {"p95_ms": 1.0},
                "render_ms": {"p95_ms": 10.0},
                "end_to_end": {
                    "p50_ms": 90.0,
                    "p95_ms": 120.0,
                    "p99_ms": 150.0,
                },
            },
            "memory": {"peak_working_set_bytes": 1000},
            "buffering": {
                "max_in_flight_pose_frames": 1,
                "max_pipeline_history_frames": 256,
                "pipeline_history_capacity_frames": 256,
            },
            "counts": {
                "squats": 1,
                "jumps": 6,
                "bicep_curl": 0,
                "shoulder_press": 0,
            },
            "active_upper_body_exercises": [],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "benchmark.json"
            json_path = Path(temp_dir) / "summary.json"
            markdown_path = Path(temp_dir) / "summary.md"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            summary = build_summary([report_path])
            write_summary(summary, json_path, markdown_path)
            markdown = markdown_path.read_text(encoding="utf-8")
        self.assertIn("1/6/off/off", markdown)
        self.assertIn("Upper-body counts show off", markdown)


if __name__ == "__main__":
    unittest.main()
