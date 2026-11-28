from __future__ import annotations

import unittest

from benchmarks.run_benchmark import _score_event_times
from biomechanics.pipeline import PipelineManager
from tests.helpers.sample_frames import make_pose_frame


class BenchmarkTests(unittest.TestCase):
    def test_event_matching_is_one_to_one_with_timing_tolerance(self) -> None:
        score = _score_event_times(
            predicted_ms=[100, 120, 700],
            expected_ms=[110, 1000],
            tolerance_ms=100,
        )
        self.assertEqual(score["true_positives"], 1)
        self.assertAlmostEqual(float(score["precision"]), 1.0 / 3.0)
        self.assertEqual(score["recall"], 0.5)
        self.assertEqual(score["false_positives"], 2)
        self.assertEqual(score["false_negatives"], 1)

    def test_empty_event_sets_have_perfect_precision_and_recall(self) -> None:
        score = _score_event_times([], [], tolerance_ms=500)
        self.assertEqual(score["true_positives"], 0)
        self.assertEqual(score["precision"], 1.0)
        self.assertEqual(score["recall"], 1.0)
        self.assertEqual(score["f1"], 1.0)

    def test_event_score_reports_f1_false_events_and_signed_delay(self) -> None:
        score = _score_event_times(
            predicted_ms=[100, 300, 900],
            expected_ms=[110, 600],
            tolerance_ms=50,
        )
        self.assertEqual(score["true_positives"], 1)
        self.assertEqual(score["false_positives"], 2)
        self.assertEqual(score["false_negatives"], 1)
        self.assertAlmostEqual(float(score["f1"]), 0.4)
        self.assertEqual(score["mean_detection_delay_ms"], -10.0)

    def test_angle_error_uses_nearest_annotated_output(self) -> None:
        from benchmarks.run_benchmark import _angle_error

        output = PipelineManager().process_frame(
            make_pose_frame(timestamp_ms=100, frame_id=0)
        )
        measured = output.joint_rom["left_knee"].current_angle_deg
        score = _angle_error(
            [output],
            [
                {
                    "timestamp_ms": 105,
                    "joint": "left_knee",
                    "angle_deg": measured + 2.0,
                }
            ],
            10,
        )
        self.assertEqual(score["matched_samples"], 1)
        self.assertEqual(score["unmatched_samples"], 0)
        self.assertAlmostEqual(float(score["mean_absolute_error_deg"]), 2.0)


if __name__ == "__main__":
    unittest.main()
