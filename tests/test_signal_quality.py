from __future__ import annotations

import unittest

from benchmarks.signal_quality import _lag_estimate, _rms_frame_step, analyze_trace
from tests.helpers.sample_frames import make_pose_frame


class SignalQualityTests(unittest.TestCase):
    def test_jitter_uses_rms_of_consecutive_samples(self) -> None:
        self.assertAlmostEqual(_rms_frame_step([0.0, 3.0, 7.0]), (12.5) ** 0.5)
        self.assertIsNone(_rms_frame_step([float("nan"), 1.0]))

    def test_cross_correlation_reports_positive_smoothing_delay(self) -> None:
        raw = [0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0]
        delayed = [0.0, 0.0, 1.0, 2.0, 3.0, 2.0, 1.0]
        lag_ms, correlation = _lag_estimate(
            list(range(0, 700, 100)),
            raw,
            delayed,
            maximum_lag_samples=2,
        )
        self.assertEqual(lag_ms, 100.0)
        self.assertAlmostEqual(float(correlation), 1.0)

    def test_trace_analysis_compares_configured_time_constants(self) -> None:
        frames = [
            make_pose_frame(timestamp_ms=index * 33, frame_id=index, knee_y=0.71 - index * 0.01)
            for index in range(5)
        ]
        report = analyze_trace(
            frames,
            time_constants_ms=(20.0, 80.0),
            selected_time_constant_ms=80.0,
        )
        self.assertEqual(report["frame_count"], 5)
        self.assertEqual(len(report["smoothing_sweep"]), 2)
        comparisons = report["selected_signal_comparisons"]
        self.assertTrue(any(item["name"] == "left_knee" for item in comparisons))
        self.assertTrue(any(item["name"] == "image_landmark_27_y" for item in comparisons))

    def test_reference_segments_and_missing_landmark_recovery_are_reported(self) -> None:
        frames = [
            make_pose_frame(timestamp_ms=index * 40, frame_id=index)
            for index in range(5)
        ]
        frames[2].landmarks[27].visibility = 0.1
        report = analyze_trace(
            frames,
            time_constants_ms=(40.0,),
            selected_time_constant_ms=40.0,
            reference_segments=[
                {"label": "stationary", "start_frame": 0, "end_frame": 2},
                {"label": "moving", "start_frame": 2, "end_frame": 4},
            ],
        )
        self.assertEqual(
            [segment["status"] for segment in report["reference_segment_results"]],
            ["measured", "measured"],
        )
        recovery = report["missing_landmark_recovery"]
        self.assertGreater(recovery["missing_observations"], 0)
        self.assertGreater(recovery["recovered_dropout_runs"], 0)


if __name__ == "__main__":
    unittest.main()
