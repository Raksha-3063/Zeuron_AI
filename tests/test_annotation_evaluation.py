from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.evaluate_annotations import (
    _angle_errors,
    _match_frames,
    _score_events,
    evaluate_annotations,
)
from biomechanics.models import PoseFrame


class AnnotationEvaluationTests(unittest.TestCase):
    def test_matching_is_one_to_one_and_optimizes_nearby_events(self) -> None:
        self.assertEqual(
            _match_frames([10, 12], [11, 13], tolerance_frames=1),
            [(10, 11), (12, 13)],
        )
        self.assertEqual(
            _match_frames([10], [10, 11], tolerance_frames=1),
            [(10, 10)],
        )

    def test_matching_respects_tolerance_and_validates_it(self) -> None:
        self.assertEqual(
            _match_frames([10], [14], tolerance_frames=3),
            [],
        )
        with self.assertRaises(ValueError):
            _match_frames([10], [10], tolerance_frames=-1)

    def test_event_scores_report_one_to_one_counts_and_signed_delay(self) -> None:
        score = _score_events(
            predicted=[(10, 340), (15, 510)],
            expected_frames=[11, 30],
            timestamps_by_frame={11: 374, 30: 1020},
            tolerance_frames=2,
        )
        self.assertEqual(score["true_positives"], 1)
        self.assertEqual(score["false_positives"], 1)
        self.assertEqual(score["false_negatives"], 1)
        self.assertEqual(score["mean_detection_delay_frames"], -1.0)
        self.assertEqual(score["mean_detection_delay_ms"], -34.0)

    def test_angle_report_calculates_mae_rmse_and_maximum_error(self) -> None:
        outputs = [
            SimpleNamespace(
                frame_id=index,
                joint_rom={
                    "left_knee": SimpleNamespace(current_angle_deg=value)
                },
            )
            for index, value in ((10, 20.0), (11, 30.0))
        ]
        score = _angle_errors(
            outputs,
            [
                {"frame": 10, "joint": "left_knee", "angle_deg": 22.0},
                {"frame": 11, "joint": "left_knee", "angle_deg": 34.0},
            ],
            tolerance_frames=0,
        )
        self.assertEqual(score["mae_deg"], 3.0)
        self.assertAlmostEqual(float(score["rmse_deg"]), (10.0) ** 0.5)
        self.assertEqual(score["maximum_absolute_error_deg"], 4.0)

    def test_upper_body_labels_require_the_matching_detector_mode(self) -> None:
        annotations = {
            "schema_version": 1,
            "reviewer": "Manual reviewer",
            "reviewed": True,
            "bicep_curl_repetitions": [{"start_frame": 2, "end_frame": 8}],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "annotations.json"
            path.write_text(json.dumps(annotations), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Enable --exercise bicep_curl"):
                evaluate_annotations(Path("unused.jsonl"), path)

    def test_reviewed_annotations_cannot_contain_pending_drafts(self) -> None:
        annotations = {
            "schema_version": 1,
            "reviewer": "Manual reviewer",
            "reviewed": True,
            "pending_annotations": [
                {"type": "jump", "takeoff_frame": 8, "landing_frame": None}
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "annotations.json"
            path.write_text(json.dumps(annotations), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pending"):
                evaluate_annotations(Path("unused.jsonl"), path)

    def test_unselected_upper_body_modes_are_not_scored_as_zero_false_alarms(self) -> None:
        annotations = {
            "schema_version": 1,
            "reviewer": "Manual reviewer",
            "reviewed": True,
            "squat_repetitions": [],
            "jump_repetitions": [],
            "bicep_curl_repetitions": [],
            "shoulder_press_repetitions": [],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "annotations.json"
            path.write_text(json.dumps(annotations), encoding="utf-8")
            with patch(
                "benchmarks.evaluate_annotations.load_frames_jsonl",
                return_value=[PoseFrame(timestamp_ms=0, frame_id=0, landmarks=[])],
            ):
                report = evaluate_annotations(Path("unused.jsonl"), path)
        self.assertNotIn("bicep_curl_repetitions", report)
        self.assertNotIn("shoulder_press_repetitions", report)


if __name__ == "__main__":
    unittest.main()
