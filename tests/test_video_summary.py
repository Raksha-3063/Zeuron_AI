from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.summarize_videos import summarize_trace, write_summary
from adapters.mediapipe_video_runner import save_frames_jsonl
from tests.helpers.sample_frames import make_pose_frame


class VideoSummaryTests(unittest.TestCase):
    def test_trace_summary_and_exports_keep_structured_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            trace = root / "video_1_session.jsonl"
            save_frames_jsonl(
                iter(
                    [
                        make_pose_frame(frame_id=0, timestamp_ms=0),
                        make_pose_frame(frame_id=1, timestamp_ms=33),
                    ]
                ),
                trace,
            )

            row = summarize_trace(trace)
            self.assertEqual(row["video"], "video_1")
            self.assertEqual(row["frames"], 2)
            self.assertEqual(row["tracked_frames"], 2)
            self.assertIsNone(row["last_jump_flight_time_ms"])
            self.assertIn("engine_latency_p95_ms", row)
            self.assertIn("left_knee_rom_deg", row)

            csv_path, json_path, markdown_path = write_summary(
                [row],
                output_dir=root / "summary",
            )
            with csv_path.open(encoding="utf-8", newline="") as file:
                csv_rows = list(csv.DictReader(file))
            self.assertEqual(csv_rows[0]["video"], "video_1")
            structured = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(structured[0]["frames"], 2)
            markdown = markdown_path.read_text(encoding="utf-8")
            self.assertIn("| Video | Frames |", markdown)
            self.assertIn("| video_1 | 2 |", markdown)


if __name__ == "__main__":
    unittest.main()
