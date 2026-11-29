from __future__ import annotations

import math
import unittest

from biomechanics.angle_calculator import (
    compute_angle_2d,
    compute_angle_3d,
    compute_joint_angles,
    compute_pose_joint_angles,
    compute_pose_shoulder_abduction,
    estimate_leg_extension,
)
from biomechanics.jump_analytics import JumpAnalyzer
from biomechanics.kinematics import (
    compute_angular_velocity,
    compute_vertical_velocity,
    estimate_jump_height_m,
)
from biomechanics.models import Landmark, PoseFrame
from biomechanics.pipeline import PipelineManager
from biomechanics.pose_processor import preprocess_frame
from biomechanics.rom import JointROMEngine
from biomechanics.squat_analytics import (
    SquatAnalyzer,
    SquatThresholds,
    classify_squat_depth,
)
from biomechanics.smoothing import TimestampEMAFilter
from biomechanics.upper_body_analytics import ExerciseRepAnalyzer, ExerciseThresholds
from benchmarks.validate_angle_geometry import validate_angle_geometry
from tests.helpers.sample_frames import make_pose_frame


class AnalyticsTests(unittest.TestCase):
    def test_mathematical_angle_validation_report_has_negligible_error(self) -> None:
        report = validate_angle_geometry()
        self.assertEqual(len(report["metrics_by_joint"]), 5)
        for metrics in report["metrics_by_joint"].values():
            self.assertLess(float(metrics["maximum_absolute_error_deg"]), 1e-8)

    def test_degenerate_joint_angle_is_ignored_as_nan(self) -> None:
        angle = compute_angle_2d(
            Landmark(1.0, 1.0),
            Landmark(1.0, 1.0),
            Landmark(2.0, 2.0),
        )
        self.assertNotEqual(angle, angle)
        non_finite = compute_angle_2d(
            Landmark(math.nan, 0.0),
            Landmark(0.0, 0.0),
            Landmark(1.0, 0.0),
        )
        self.assertTrue(math.isnan(non_finite))
        partial_angles = compute_joint_angles({"left_hip": Landmark(0.0, 0.0)})
        self.assertTrue(math.isnan(partial_angles.left_knee))
        self.assertTrue(math.isnan(estimate_leg_extension({})))
        self.assertTrue(
            math.isnan(
                estimate_leg_extension(
                    {
                        "left_hip": Landmark(math.inf, 0.0),
                        "left_ankle": Landmark(0.0, 1.0),
                        "right_hip": Landmark(0.0, 0.0),
                        "right_ankle": Landmark(0.0, 1.0),
                    }
                )
            )
        )

    def test_world_angles_are_preferred_without_per_joint_image_fallback(self) -> None:
        frame = make_pose_frame()
        world = [
            Landmark(0.0, 0.0, 0.0, visibility=0.99, presence=0.99)
            for _ in range(33)
        ]
        world[23] = Landmark(0.0, 0.0, 0.0)
        world[25] = Landmark(0.0, 1.0, 0.0)
        world[27] = Landmark(1.0, 1.0, 0.0)
        frame.world_landmarks = world

        auto_angles = compute_pose_joint_angles(frame)
        image_angles = compute_pose_joint_angles(frame, coordinate_space="image")
        self.assertAlmostEqual(auto_angles["left_knee"], 90.0)
        self.assertAlmostEqual(image_angles["left_knee"], 0.0)

        frame.world_landmarks = world[:27]
        explicit_world_angles = compute_pose_joint_angles(frame)
        self.assertNotIn("left_knee", explicit_world_angles)
        self.assertAlmostEqual(
            compute_pose_joint_angles(frame, coordinate_space="image")["left_knee"],
            0.0,
        )

    def test_world_angle_requires_valid_presence_and_finite_coordinates(self) -> None:
        frame = make_pose_frame()
        world = [
            Landmark(0.0, 0.0, 0.0, visibility=0.99, presence=0.99)
            for _ in range(33)
        ]
        world[23] = Landmark(0.0, 0.0, 0.0)
        world[25] = Landmark(0.0, 1.0, 0.0, presence=0.1)
        world[27] = Landmark(1.0, 1.0, 0.0)
        frame.world_landmarks = world
        self.assertNotIn("left_knee", compute_pose_joint_angles(frame))

        world[25] = Landmark(math.inf, 1.0, 0.0)
        self.assertNotIn("left_knee", compute_pose_joint_angles(frame))

    def test_pose_processing_accepts_empty_partial_and_low_confidence_poses(self) -> None:
        empty = preprocess_frame(PoseFrame(timestamp_ms=0, frame_id=0, landmarks=[]))
        self.assertEqual(empty.confidence, 0.0)
        self.assertTrue(math.isnan(empty.hip_center.y))
        partial = preprocess_frame(
            PoseFrame(timestamp_ms=0, frame_id=0, landmarks=[Landmark(0.0, 0.0)] * 12)
        )
        self.assertNotIn("left_hip", partial.joints)
        weak = make_pose_frame(visibility=0.05)
        self.assertEqual(preprocess_frame(weak).joints, {})

    def test_compute_angle_3d_and_degenerate_vectors(self) -> None:
        angle = compute_angle_3d(
            Landmark(1.0, 0.0, 0.0),
            Landmark(0.0, 0.0, 0.0),
            Landmark(0.0, 1.0, 0.0),
        )
        self.assertAlmostEqual(angle, 90.0)
        self.assertTrue(
            math.isnan(
                compute_angle_3d(
                    Landmark(0.0, 0.0, 0.0),
                    Landmark(0.0, 0.0, 0.0),
                    Landmark(1.0, 0.0, 0.0),
                )
            )
        )
        self.assertAlmostEqual(
            compute_angle_3d(
                Landmark(-1.0, 0.0, 0.0),
                Landmark(0.0, 0.0, 0.0),
                Landmark(1.0, 0.0, 0.0),
            ),
            180.0,
        )
        self.assertAlmostEqual(
            compute_angle_3d(
                Landmark(1.0, 0.0, 0.0),
                Landmark(0.0, 0.0, 0.0),
                Landmark(2**-0.5, 2**-0.5, 0.0),
            ),
            45.0,
        )

    def test_compute_angle_2d_known_geometries(self) -> None:
        origin = Landmark(0.0, 0.0)
        self.assertAlmostEqual(
            compute_angle_2d(Landmark(-1.0, 0.0), origin, Landmark(1.0, 0.0)),
            180.0,
        )
        self.assertAlmostEqual(
            compute_angle_2d(
                Landmark(1.0, 0.0),
                origin,
                Landmark(math.sqrt(0.5), math.sqrt(0.5)),
            ),
            45.0,
        )
        self.assertAlmostEqual(
            compute_angle_2d(Landmark(1.0, 0.0), origin, Landmark(2.0, 0.0)),
            0.0,
        )

    def test_image_angles_scale_normalized_axes_to_pixels(self) -> None:
        frame = make_pose_frame()
        frame.image_width = 200
        frame.image_height = 100
        frame.landmarks[23] = Landmark(0.25, 0.50)
        frame.landmarks[25] = Landmark(0.50, 0.50)
        frame.landmarks[27] = Landmark(0.75, 0.75)
        angles = compute_pose_joint_angles(frame, coordinate_space="image")
        self.assertAlmostEqual(angles["left_knee"], 26.565051, places=5)

    def test_knee_hip_and_elbow_flexion_proxies_for_known_45_degree_geometry(self) -> None:
        diagonal = 2**-0.5
        triplets = {
            "left_elbow": (11, 13, 15),
            "left_hip": (11, 23, 25),
            "left_knee": (23, 25, 27),
            "right_knee": (24, 26, 28),
        }
        for joint, (first, vertex, last) in triplets.items():
            frame = make_pose_frame()
            frame.image_width = frame.image_height = 720
            frame.landmarks[first] = Landmark(1.0, 0.0)
            frame.landmarks[vertex] = Landmark(0.0, 0.0)
            frame.landmarks[last] = Landmark(-diagonal, diagonal)
            angles = compute_pose_joint_angles(frame, coordinate_space="image")
            self.assertAlmostEqual(angles[joint], 45.0)

    def test_shoulder_flexion_and_frontal_abduction_geometry(self) -> None:
        for expected, elbow_point in (
            (0.0, (0.5, 0.8)),
            (90.0, (0.8, 0.5)),
            (180.0, (0.5, 0.2)),
        ):
            frame = make_pose_frame()
            frame.image_width = frame.image_height = 720
            frame.landmarks[23] = Landmark(0.5, 0.8)
            frame.landmarks[11] = Landmark(0.5, 0.5)
            frame.landmarks[13] = Landmark(*elbow_point)
            self.assertAlmostEqual(
                compute_pose_joint_angles(frame, coordinate_space="image")[
                    "left_shoulder"
                ],
                expected,
            )
            self.assertAlmostEqual(
                compute_pose_shoulder_abduction(frame)["left_shoulder"],
                expected,
            )

    def test_bicep_curl_and_shoulder_press_state_machines_count_once(self) -> None:
        cases = (
            ("bicep_curl", ExerciseThresholds(35.0, 80.0), [20, 45, 95, 55, 20]),
            (
                "shoulder_press",
                ExerciseThresholds(45.0, 120.0),
                [30, 60, 135, 80, 30],
            ),
        )
        for exercise_name, thresholds, angles in cases:
            analyzer = ExerciseRepAnalyzer(exercise_name, thresholds)
            events = []
            for frame_id, angle in enumerate(angles):
                _, _, frame_events = analyzer.update(
                    timestamp_ms=frame_id * 100,
                    angle_deg=angle,
                )
                events.extend(frame_events)
            self.assertEqual(analyzer.repetition_count, 1)
            self.assertEqual(
                [event.event_type for event in events],
                [f"{exercise_name}_rep"],
            )

    def test_upper_body_exercise_modes_are_disabled_by_default(self) -> None:
        output = PipelineManager().process_frame(make_pose_frame())
        self.assertEqual(output.exercise_counts["bicep_curl"], 0)
        self.assertEqual(output.exercise_counts["shoulder_press"], 0)
        self.assertEqual(output.exercise_states["bicep_curl"], "disabled")
        self.assertEqual(output.exercise_states["shoulder_press"], "disabled")

    def test_upper_body_tracker_does_not_count_partial_or_tracking_lost_reps(self) -> None:
        analyzer = ExerciseRepAnalyzer(
            "bicep_curl",
            ExerciseThresholds(35.0, 80.0, maximum_tracking_gap_ms=200),
        )
        for timestamp_ms, angle in ((0, 20.0), (100, 50.0), (200, 30.0)):
            analyzer.update(timestamp_ms=timestamp_ms, angle_deg=angle)
        self.assertEqual(analyzer.repetition_count, 0)
        analyzer.update(timestamp_ms=300, angle_deg=20.0)
        analyzer.update(timestamp_ms=400, angle_deg=90.0)
        analyzer.update(timestamp_ms=700, angle_deg=20.0)
        self.assertEqual(analyzer.repetition_count, 0)

    def test_pipeline_exposes_completed_bicep_curl_repetition(self) -> None:
        pipeline = PipelineManager(
            smoothing_time_constant_ms=20.0,
            active_exercises={"bicep_curl"},
        )
        outputs = []
        for frame_id, flexion_deg in enumerate((20.0, 20.0, 100.0, 100.0, 20.0)):
            frame = make_pose_frame(timestamp_ms=frame_id * 100, frame_id=frame_id)
            for shoulder_index, elbow_index, wrist_index, shoulder_x in (
                (11, 13, 15, 0.35),
                (12, 14, 16, 0.65),
            ):
                elbow_x = shoulder_x
                elbow_y = 0.50
                wrist_angle = math.radians(90.0 - flexion_deg)
                frame.landmarks[shoulder_index] = Landmark(shoulder_x, 0.30)
                frame.landmarks[elbow_index] = Landmark(elbow_x, elbow_y)
                frame.landmarks[wrist_index] = Landmark(
                    elbow_x + 0.10 * math.cos(wrist_angle),
                    elbow_y + 0.10 * math.sin(wrist_angle),
                )
            outputs.append(pipeline.process_frame(frame))
        self.assertEqual(outputs[-1].exercise_counts["bicep_curl"], 1)
        self.assertEqual(
            [event.event_type for event in outputs[-1].events],
            ["bicep_curl_rep"],
        )

    def test_pipeline_exposes_completed_shoulder_press_repetition(self) -> None:
        pipeline = PipelineManager(
            smoothing_time_constant_ms=20.0,
            active_exercises={"shoulder_press"},
        )
        outputs = []
        for frame_id, elevation_deg in enumerate((30.0, 60.0, 135.0, 80.0, 30.0)):
            frame = make_pose_frame(timestamp_ms=frame_id * 100, frame_id=frame_id)
            frame.image_width = frame.image_height = 720
            for shoulder_index, hip_index, elbow_index, x in (
                (11, 23, 13, 0.35),
                (12, 24, 14, 0.65),
            ):
                shoulder_y = 0.40
                radius = 0.30
                angle_rad = math.radians(elevation_deg)
                frame.landmarks[shoulder_index] = Landmark(x, shoulder_y)
                frame.landmarks[hip_index] = Landmark(x, shoulder_y + radius)
                frame.landmarks[elbow_index] = Landmark(
                    x + radius * math.sin(angle_rad),
                    shoulder_y + radius * math.cos(angle_rad),
                )
            outputs.append(pipeline.process_frame(frame))
        self.assertEqual(outputs[-1].exercise_counts["shoulder_press"], 1)
        self.assertEqual(
            [event.event_type for event in outputs[-1].events],
            ["shoulder_press_rep"],
        )

    def test_pose_frame_rejects_invalid_timestamps_and_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            PoseFrame(timestamp_ms=-1, frame_id=0, landmarks=[])
        with self.assertRaises(ValueError):
            PoseFrame(timestamp_ms=0, frame_id=0, landmarks=[], image_width=0)
        with self.assertRaises(ValueError):
            PoseFrame.from_dict(
                {"timestamp_ms": 1.5, "frame_id": 0, "landmarks": []}
            )

    def test_pose_confidence_thresholds_and_values_are_bounded(self) -> None:
        with self.assertRaises(ValueError):
            preprocess_frame(make_pose_frame(), minimum_visibility=1.1)
        frame = make_pose_frame()
        frame.landmarks[23].visibility = 1.5
        self.assertNotIn("left_hip", preprocess_frame(frame).joints)

    def test_rom_tracks_range_average_and_seconds_based_derivatives(self) -> None:
        engine = JointROMEngine()
        engine.update({"left_knee": 0.0}, 0)
        metrics = engine.update({"left_knee": 30.0}, 100)
        knee = metrics["left_knee"]
        self.assertEqual(knee.range_of_motion_deg, 30.0)
        self.assertEqual(knee.average_angle_deg, 15.0)
        self.assertEqual(knee.angular_velocity_deg_s, 300.0)
        self.assertEqual(knee.rom_status, "within_reference")
        accelerating = engine.update({"left_knee": 60.0}, 200)["left_knee"]
        self.assertEqual(accelerating.angular_acceleration_deg_s2, 0.0)
        above_reference = engine.update({"left_knee": 140.0}, 300)["left_knee"]
        self.assertEqual(above_reference.rom_status, "above_reference")
        with self.assertRaises(ValueError):
            engine.update({"left_knee": 150.0}, 300)
        with self.assertRaises(ValueError):
            JointROMEngine(minimum_confidence=math.nan)

    def test_rom_velocity_uses_irregular_observation_intervals(self) -> None:
        engine = JointROMEngine()
        engine.update({"left_knee": 0.0}, 0)
        first = engine.update({"left_knee": 20.0}, 200)["left_knee"]
        second = engine.update({"left_knee": 40.0}, 500)["left_knee"]
        self.assertAlmostEqual(first.angular_velocity_deg_s, 100.0)
        self.assertAlmostEqual(second.angular_velocity_deg_s, 200.0 / 3.0)
        self.assertAlmostEqual(
            second.angular_acceleration_deg_s2,
            (200.0 / 3.0 - 100.0) / 0.3,
        )

    def test_squat_depth_classification_uses_both_joint_ranges(self) -> None:
        self.assertEqual(classify_squat_depth(50.0, 55.0), "quarter")
        self.assertEqual(classify_squat_depth(50.0, 95.0), "unclassified")
        with self.assertRaises(ValueError):
            SquatAnalyzer(
                thresholds=SquatThresholds(
                    start_flexion_deg=20.0,
                    return_flexion_deg=25.0,
                )
            )

    def test_squat_analyzer_counts_completed_reps_and_reports_timing(self) -> None:
        analyzer = SquatAnalyzer()
        observations = [
            (0, 0.0, 0.0),
            (100, 45.0, 45.0),
            (200, 55.0, 55.0),
            (300, 40.0, 40.0),
            (400, 15.0, 15.0),
            (500, 0.0, 0.0),
        ]
        events = []
        for timestamp, hip, knee in observations:
            metrics, frame_events = analyzer.update(
                timestamp_ms=timestamp,
                left_hip_flexion_deg=hip,
                right_hip_flexion_deg=hip,
                left_knee_flexion_deg=knee,
                right_knee_flexion_deg=knee,
            )
            events.extend(frame_events)

        self.assertEqual(metrics.repetition_count, 1)
        self.assertEqual(metrics.classification, "quarter")
        self.assertEqual(metrics.descent_time_ms, 100.0)
        self.assertEqual(metrics.ascent_time_ms, 200.0)
        self.assertEqual(metrics.total_rep_duration_ms, 300.0)
        self.assertEqual(metrics.bottom_position_duration_ms, 100.0)
        self.assertEqual(len(events), 1)

    def test_squat_partial_repetition_is_not_counted(self) -> None:
        analyzer = SquatAnalyzer()
        for timestamp_ms, angle in ((0, 0.0), (100, 45.0), (200, 55.0)):
            metrics, _ = analyzer.update(
                timestamp_ms=timestamp_ms,
                left_hip_flexion_deg=angle,
                right_hip_flexion_deg=angle,
                left_knee_flexion_deg=angle,
                right_knee_flexion_deg=angle,
            )
        self.assertEqual(metrics.repetition_count, 0)
        analyzer.tracking_lost()
        self.assertEqual(analyzer.metrics.repetition_count, 0)
        self.assertEqual(analyzer.metrics.state, "standing")

    def test_squat_consecutive_repetitions_count_once_each(self) -> None:
        analyzer = SquatAnalyzer()
        observations = (
            (0, 0.0),
            (100, 45.0),
            (200, 55.0),
            (300, 40.0),
            (400, 15.0),
            (500, 0.0),
            (600, 0.0),
            (700, 45.0),
            (800, 55.0),
            (900, 40.0),
            (1000, 15.0),
            (1100, 0.0),
        )
        events = []
        for timestamp_ms, angle in observations:
            metrics, frame_events = analyzer.update(
                timestamp_ms=timestamp_ms,
                left_hip_flexion_deg=angle,
                right_hip_flexion_deg=angle,
                left_knee_flexion_deg=angle,
                right_knee_flexion_deg=angle,
            )
            events.extend(frame_events)
        self.assertEqual(metrics.repetition_count, 2)
        self.assertEqual(len(events), 2)

    def test_squat_boundary_noise_does_not_count_without_return_hysteresis(self) -> None:
        analyzer = SquatAnalyzer()
        for timestamp_ms, angle in enumerate(
            (0.0, 31.0, 29.0, 32.0, 28.0, 31.0, 26.0, 28.0), start=0
        ):
            metrics, events = analyzer.update(
                timestamp_ms=timestamp_ms * 33,
                left_hip_flexion_deg=angle,
                right_hip_flexion_deg=angle,
                left_knee_flexion_deg=angle,
                right_knee_flexion_deg=angle,
            )
            self.assertEqual(events, [])
        self.assertEqual(metrics.repetition_count, 0)
        self.assertNotEqual(metrics.state, "standing")

    def test_jump_requires_both_feet_and_reports_height_in_meters(self) -> None:
        analyzer = JumpAnalyzer(minimum_flight_time_ms=100)
        initial = dict(
            left_hip_flexion_deg=0.0,
            right_hip_flexion_deg=0.0,
            left_knee_flexion_deg=10.0,
            right_knee_flexion_deg=12.0,
        )
        analyzer.update(
            timestamp_ms=0,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.5,
            **initial,
        )
        analyzer.update(
            timestamp_ms=100,
            left_ankle_y=0.8,
            right_ankle_y=0.8,
            hip_center_y=0.4,
            **initial,
        )
        self.assertTrue(analyzer.metrics.in_air)
        metrics, events = analyzer.update(
            timestamp_ms=300,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.5,
            **initial,
        )
        self.assertEqual(metrics.repetition_count, 1)
        self.assertEqual(metrics.flight_time_ms, 200.0)
        self.assertAlmostEqual(metrics.estimated_height_m, 0.04905)
        self.assertEqual([event.event_type for event in events], ["landing"])

    def test_jump_does_not_start_when_only_one_ankle_moves_up(self) -> None:
        analyzer = JumpAnalyzer()
        angles = dict(
            left_hip_flexion_deg=0.0,
            right_hip_flexion_deg=0.0,
            left_knee_flexion_deg=0.0,
            right_knee_flexion_deg=0.0,
        )
        analyzer.update(
            timestamp_ms=0,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.5,
            **angles,
        )
        metrics, _ = analyzer.update(
            timestamp_ms=100,
            left_ankle_y=0.8,
            right_ankle_y=0.9,
            hip_center_y=0.4,
            **angles,
        )
        self.assertFalse(metrics.in_air)

    def test_jump_takeoff_requires_hip_to_rise_with_both_ankles(self) -> None:
        analyzer = JumpAnalyzer()
        angles = dict(
            left_hip_flexion_deg=0.0,
            right_hip_flexion_deg=0.0,
            left_knee_flexion_deg=0.0,
            right_knee_flexion_deg=0.0,
        )
        analyzer.update(
            timestamp_ms=0,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.5,
            **angles,
        )
        metrics, _ = analyzer.update(
            timestamp_ms=100,
            left_ankle_y=0.8,
            right_ankle_y=0.8,
            hip_center_y=0.55,
            **angles,
        )
        self.assertFalse(metrics.in_air)

    def test_jump_landing_requires_hip_and_both_ankles_to_descend(self) -> None:
        analyzer = JumpAnalyzer(minimum_flight_time_ms=100)
        angles = dict(
            left_hip_flexion_deg=0.0,
            right_hip_flexion_deg=0.0,
            left_knee_flexion_deg=0.0,
            right_knee_flexion_deg=0.0,
        )
        analyzer.update(
            timestamp_ms=0,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.5,
            **angles,
        )
        analyzer.update(
            timestamp_ms=100,
            left_ankle_y=0.8,
            right_ankle_y=0.8,
            hip_center_y=0.4,
            **angles,
        )
        metrics, _ = analyzer.update(
            timestamp_ms=200,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.4,
            **angles,
        )
        self.assertTrue(metrics.in_air)
        metrics, events = analyzer.update(
            timestamp_ms=300,
            left_ankle_y=0.92,
            right_ankle_y=0.92,
            hip_center_y=0.5,
            **angles,
        )
        self.assertFalse(metrics.in_air)
        self.assertEqual(metrics.repetition_count, 1)
        self.assertEqual([event.event_type for event in events], ["landing"])

    def test_downward_motion_away_from_ground_is_not_landing(self) -> None:
        analyzer = JumpAnalyzer(minimum_flight_time_ms=100)
        analyzer.update(
            timestamp_ms=0,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.5,
        )
        analyzer.update(
            timestamp_ms=100,
            left_ankle_y=0.8,
            right_ankle_y=0.8,
            hip_center_y=0.4,
        )
        metrics, events = analyzer.update(
            timestamp_ms=200,
            left_ankle_y=0.75,
            right_ankle_y=0.75,
            hip_center_y=0.45,
        )
        self.assertTrue(metrics.in_air)
        self.assertEqual(metrics.repetition_count, 0)
        self.assertEqual(events, [])

    def test_jump_cooldown_prevents_immediate_retrigger(self) -> None:
        analyzer = JumpAnalyzer(
            minimum_flight_time_ms=100,
            takeoff_cooldown_ms=250,
        )
        analyzer.update(
            timestamp_ms=0,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.5,
        )
        analyzer.update(
            timestamp_ms=100,
            left_ankle_y=0.8,
            right_ankle_y=0.8,
            hip_center_y=0.4,
        )
        analyzer.update(
            timestamp_ms=200,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.5,
        )
        metrics, _ = analyzer.update(
            timestamp_ms=300,
            left_ankle_y=0.8,
            right_ankle_y=0.8,
            hip_center_y=0.4,
        )
        self.assertEqual(metrics.repetition_count, 1)
        self.assertFalse(metrics.in_air)

    def test_jump_duplicate_timestamp_and_long_gap_do_not_complete_jump(self) -> None:
        analyzer = JumpAnalyzer(minimum_flight_time_ms=100, maximum_frame_gap_ms=250)
        sample = dict(left_ankle_y=0.9, right_ankle_y=0.9, hip_center_y=0.5)
        analyzer.update(timestamp_ms=0, **sample)
        analyzer.update(
            timestamp_ms=100,
            left_ankle_y=0.8,
            right_ankle_y=0.8,
            hip_center_y=0.4,
        )
        self.assertTrue(analyzer.metrics.in_air)
        analyzer.update(
            timestamp_ms=100,
            left_ankle_y=0.7,
            right_ankle_y=0.7,
            hip_center_y=0.3,
        )
        self.assertTrue(analyzer.metrics.in_air)
        metrics, events = analyzer.update(timestamp_ms=500, **sample)
        self.assertFalse(metrics.in_air)
        self.assertEqual(metrics.repetition_count, 0)
        self.assertEqual(events, [])

    def test_jump_survives_single_tracking_dropout_and_counts_only_on_landing(self) -> None:
        analyzer = JumpAnalyzer(minimum_flight_time_ms=100)
        analyzer.update(
            timestamp_ms=0,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.5,
        )
        analyzer.update(
            timestamp_ms=100,
            left_ankle_y=0.8,
            right_ankle_y=0.8,
            hip_center_y=0.4,
        )
        self.assertTrue(analyzer.metrics.in_air)
        analyzer.tracking_lost(timestamp_ms=150)
        self.assertTrue(analyzer.metrics.in_air)
        metrics, events = analyzer.update(
            timestamp_ms=200,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.5,
        )
        self.assertEqual(metrics.repetition_count, 1)
        self.assertEqual([event.event_type for event in events], ["landing"])

    def test_jump_tracking_loss_beyond_gap_cancels_candidate(self) -> None:
        analyzer = JumpAnalyzer()
        analyzer.update(
            timestamp_ms=0,
            left_ankle_y=0.9,
            right_ankle_y=0.9,
            hip_center_y=0.5,
        )
        analyzer.update(
            timestamp_ms=100,
            left_ankle_y=0.8,
            right_ankle_y=0.8,
            hip_center_y=0.4,
        )
        analyzer.tracking_lost(timestamp_ms=351)
        self.assertFalse(analyzer.metrics.in_air)
        self.assertEqual(analyzer.metrics.repetition_count, 0)

    def test_squat_completed_during_jump_preparation_can_be_removed(self) -> None:
        analyzer = SquatAnalyzer()
        for timestamp, hip, knee in (
            (100, 0.0, 0.0),
            (200, 45.0, 45.0),
            (300, 55.0, 55.0),
            (400, 40.0, 40.0),
            (500, 15.0, 15.0),
            (600, 0.0, 0.0),
        ):
            analyzer.update(
                timestamp_ms=timestamp,
                left_hip_flexion_deg=hip,
                right_hip_flexion_deg=hip,
                left_knee_flexion_deg=knee,
                right_knee_flexion_deg=knee,
            )
        self.assertEqual(analyzer.repetition_count, 1)
        removed = analyzer.discard_reps_for_jump(
            takeoff_timestamp_ms=800,
            landing_timestamp_ms=1200,
            preparation_window_ms=600,
        )
        self.assertEqual(removed, 1)
        self.assertEqual(analyzer.repetition_count, 0)

    def test_kinematic_derivatives_use_seconds_and_jump_height_milliseconds(self) -> None:
        self.assertAlmostEqual(compute_vertical_velocity(0.7, 0.8, 100), -1.0)
        self.assertAlmostEqual(compute_angular_velocity(30.0, 0.0, 100), 300.0)
        self.assertAlmostEqual(estimate_jump_height_m(200), 0.04905)
        self.assertTrue(math.isnan(compute_vertical_velocity(1.0, 0.0, 0.0)))
        self.assertTrue(math.isnan(compute_angular_velocity(1.0, 0.0, -1.0)))
        self.assertTrue(math.isnan(estimate_jump_height_m(-1.0)))

    def test_squat_metrics_expose_state_machine_phases(self) -> None:
        analyzer = SquatAnalyzer()

        def update(timestamp_ms: int, angle: float) -> str:
            metrics, _ = analyzer.update(
                timestamp_ms=timestamp_ms,
                left_hip_flexion_deg=angle,
                right_hip_flexion_deg=angle,
                left_knee_flexion_deg=angle,
                right_knee_flexion_deg=angle,
            )
            return metrics.state

        self.assertEqual(update(0, 0.0), "standing")
        self.assertEqual(update(100, 45.0), "descending")
        self.assertEqual(update(200, 55.0), "descending")
        self.assertEqual(update(300, 55.0), "bottom")
        self.assertEqual(update(400, 40.0), "ascending")
        self.assertEqual(update(500, 30.0), "ascending")
        self.assertEqual(update(600, 0.0), "standing")

    def test_pipeline_exposes_independent_metric_categories(self) -> None:
        output = PipelineManager().process_frame(make_pose_frame())
        self.assertIn("left_knee", output.joint_rom)
        self.assertEqual(output.squat.repetition_count, output.squat_count)
        self.assertEqual(output.jump.repetition_count, output.jump_count)
        self.assertGreaterEqual(output.movement_quality.tracking_confidence, 0.0)
        self.assertGreaterEqual(output.movement_quality.movement_smoothness_score, 0.0)
        self.assertLessEqual(output.movement_quality.movement_smoothness_score, 1.0)
        self.assertAlmostEqual(
            output.angles.left_knee,
            180.0 - output.joint_rom["left_knee"].current_angle_deg,
        )

    def test_timestamp_ema_responds_to_elapsed_time_and_ignores_non_finite(self) -> None:
        filter_ = TimestampEMAFilter(time_constant_ms=100.0)
        self.assertEqual(filter_.update(0.0, 0), 0.0)
        short_step = filter_.update(10.0, 10)
        long_step = filter_.update(10.0, 110)
        self.assertGreater(long_step, short_step)
        self.assertEqual(filter_.update(math.nan, 120), long_step)
        with self.assertRaises(ValueError):
            TimestampEMAFilter(time_constant_ms=math.inf)

    def test_pipeline_default_smoothing_is_evidence_selected_and_legacy_window_remains(self) -> None:
        default_pipeline = PipelineManager()
        default_pipeline.process_frame(make_pose_frame())
        self.assertEqual(
            default_pipeline.angle_filters["left_knee"].time_constant_ms,
            40.0,
        )
        legacy_pipeline = PipelineManager(smoothing_window=5)
        legacy_pipeline.process_frame(make_pose_frame())
        self.assertEqual(
            legacy_pipeline.angle_filters["left_knee"].time_constant_ms,
            80.0,
        )

    def test_pipeline_recent_frame_history_is_bounded(self) -> None:
        pipeline = PipelineManager(history_size=3)
        for frame_id in range(5):
            pipeline.process_frame(make_pose_frame(timestamp_ms=frame_id * 33, frame_id=frame_id))
        recent = pipeline.get_recent_frames()
        self.assertEqual(len(recent), 3)
        self.assertEqual([frame.frame_id for frame in recent], [2, 3, 4])

    def test_pipeline_handles_tracking_loss_and_recovers(self) -> None:
        pipeline = PipelineManager()
        lost = pipeline.process_frame(
            PoseFrame(timestamp_ms=0, frame_id=0, landmarks=[])
        )
        self.assertEqual(lost.confidence, 0.0)
        self.assertTrue(math.isnan(lost.metrics.smoothed_knee_angle))
        self.assertTrue(math.isnan(lost.angles.left_shoulder))

        recovered = pipeline.process_frame(make_pose_frame(timestamp_ms=33, frame_id=1))
        self.assertGreater(recovered.confidence, 0.0)
        self.assertTrue(math.isfinite(recovered.metrics.smoothed_knee_angle))

    def test_pipeline_rejects_non_monotonic_timestamps(self) -> None:
        pipeline = PipelineManager()
        pipeline.process_frame(make_pose_frame(timestamp_ms=50, frame_id=0))
        with self.assertRaises(ValueError):
            pipeline.process_frame(make_pose_frame(timestamp_ms=50, frame_id=1))

    def test_pipeline_does_not_count_an_occluded_candidate_jump(self) -> None:
        pipeline = PipelineManager()
        standing = make_pose_frame(timestamp_ms=0, frame_id=0)
        pipeline.process_frame(standing)

        takeoff = make_pose_frame(
            timestamp_ms=100,
            frame_id=1,
            hip_y=0.42,
            knee_y=0.61,
            ankle_y=0.80,
        )
        takeoff_output = pipeline.process_frame(takeoff)
        self.assertTrue(takeoff_output.in_air)

        occluded = make_pose_frame(
            timestamp_ms=133,
            frame_id=2,
            hip_y=0.38,
            knee_y=0.57,
            ankle_y=0.75,
        )
        occluded.landmarks[27].visibility = 0.05
        occluded.landmarks[28].visibility = 0.05
        occluded_output = pipeline.process_frame(occluded)
        self.assertTrue(occluded_output.in_air)
        self.assertEqual(occluded_output.jump_count, 0)
        lost = pipeline.process_frame(
            PoseFrame(timestamp_ms=400, frame_id=3, landmarks=[])
        )
        self.assertFalse(lost.in_air)

    def test_pipeline_exposes_completed_pushup_repetition(self) -> None:
        pipeline = PipelineManager(
            smoothing_time_constant_ms=20.0,
            active_exercises={"pushup", "bicep_curl"},
        )
        outputs = []
        for frame_id, flexion_deg in enumerate((20.0, 20.0, 90.0, 90.0, 20.0)):
            frame = make_pose_frame(timestamp_ms=frame_id * 100, frame_id=frame_id)
            # Horizontal plank posture: shoulders and hips at same y level
            frame.landmarks[23] = Landmark(0.75, 0.32)
            frame.landmarks[24] = Landmark(0.75, 0.32)
            for shoulder_index, elbow_index, wrist_index, shoulder_x in (
                (11, 13, 15, 0.35),
                (12, 14, 16, 0.38),
            ):
                elbow_x = shoulder_x
                elbow_y = 0.50
                wrist_angle = math.radians(90.0 - flexion_deg)
                frame.landmarks[shoulder_index] = Landmark(shoulder_x, 0.30)
                frame.landmarks[elbow_index] = Landmark(elbow_x, elbow_y)
                frame.landmarks[wrist_index] = Landmark(
                    elbow_x + 0.10 * math.cos(wrist_angle),
                    elbow_y + 0.10 * math.sin(wrist_angle),
                )
            outputs.append(pipeline.process_frame(frame))
        self.assertEqual(outputs[-1].exercise_counts["pushup"], 1)
        self.assertEqual(outputs[-1].exercise_counts["bicep_curl"], 0)
        self.assertEqual(
            [event.event_type for event in outputs[-1].events],
            ["pushup_rep"],
        )


if __name__ == "__main__":
    unittest.main()
