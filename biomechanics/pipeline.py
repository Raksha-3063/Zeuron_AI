from __future__ import annotations

import math
import time
from collections import deque
from typing import Mapping

from biomechanics.angle_calculator import (
    compute_angle_2d,
    compute_pose_joint_angles,
    estimate_leg_extension,
)
from biomechanics.jump_analytics import JumpAnalyzer
from biomechanics.kinematics import (
    compute_angular_velocity,
    compute_vertical_velocity,
)
from biomechanics.models import (
    BiomechEvent,
    FrameMetrics,
    JointAngles,
    Landmark,
    MovementQualityMetrics,
    PipelineOutput,
    PoseFrame,
)
from biomechanics.pose_processor import ProcessedFrame, preprocess_frame
from biomechanics.rom import JointROMEngine
from biomechanics.smoothing import TimestampEMAFilter
from biomechanics.squat_analytics import SquatAnalyzer
from biomechanics.upper_body_analytics import ExerciseRepAnalyzer, ExerciseThresholds


class PipelineManager:
    def __init__(
        self,
        *,
        smoothing_window: int | None = None,
        smoothing_time_constant_ms: float = 40.0,
        history_size: int = 256,
        exercise_thresholds: Mapping[str, ExerciseThresholds] | None = None,
        active_exercises: frozenset[str] | set[str] | None = None,
    ) -> None:
        if smoothing_window is not None and smoothing_window <= 0:
            raise ValueError("smoothing_window must be positive")
        if smoothing_window is not None:
            smoothing_time_constant_ms = max(20.0, float(smoothing_window) * 16.0)
        if not math.isfinite(smoothing_time_constant_ms) or smoothing_time_constant_ms <= 0.0:
            raise ValueError("smoothing_time_constant_ms must be finite and positive")
        self.squat_analyzer = SquatAnalyzer()
        self.jump_analyzer = JumpAnalyzer()
        self.rom_engine = JointROMEngine()
        thresholds = exercise_thresholds or {}
        supported = {"bicep_curl", "shoulder_press", "pushup"}
        unknown_exercises = set(thresholds) - supported
        if unknown_exercises:
            raise ValueError(
                f"Unsupported upper-body exercise thresholds: {sorted(unknown_exercises)}"
            )
        self.active_exercises = frozenset(active_exercises or ())
        unknown_active_exercises = self.active_exercises - supported
        if unknown_active_exercises:
            raise ValueError(
                f"Unsupported upper-body exercises: {sorted(unknown_active_exercises)}"
            )
        self.upper_body_analyzers = {
            "bicep_curl": ExerciseRepAnalyzer(
                "bicep_curl",
                thresholds.get(
                    "bicep_curl",
                    ExerciseThresholds(start_angle_deg=35.0, peak_angle_deg=80.0),
                ),
            ),
            "shoulder_press": ExerciseRepAnalyzer(
                "shoulder_press",
                thresholds.get(
                    "shoulder_press",
                    ExerciseThresholds(
                        start_angle_deg=65.0,
                        peak_angle_deg=120.0,
                        hysteresis_deg=5.0,
                    ),
                ),
            ),
            "pushup": ExerciseRepAnalyzer(
                "pushup",
                thresholds.get(
                    "pushup",
                    ExerciseThresholds(
                        start_angle_deg=35.0,
                        peak_angle_deg=75.0,
                        hysteresis_deg=5.0,
                        minimum_rep_duration_ms=300,
                    ),
                ),
            ),
        }
        if history_size <= 0:
            raise ValueError("history_size must be positive")
        self._smoothing_time_constant_ms = smoothing_time_constant_ms
        self.velocity_filter = TimestampEMAFilter(
            time_constant_ms=self._smoothing_time_constant_ms
        )
        self.angle_filters: dict[str, TimestampEMAFilter] = {}
        self.previous_frame: ProcessedFrame | None = None
        self.previous_knee_angle: float | None = None
        self._last_timestamp_ms: int | None = None
        self.frame_buffer: deque[PipelineOutput] = deque(maxlen=history_size)

    def process_frame(self, frame: PoseFrame) -> PipelineOutput:
        started_ns = time.perf_counter_ns()
        if (
            self._last_timestamp_ms is not None
            and frame.timestamp_ms <= self._last_timestamp_ms
        ):
            raise ValueError(
                "PoseFrame timestamps must be strictly increasing "
                f"(previous={self._last_timestamp_ms}, current={frame.timestamp_ms})"
            )
        self._last_timestamp_ms = frame.timestamp_ms

        processed = preprocess_frame(frame)
        has_hips = {"left_hip", "right_hip"} <= processed.joints.keys()
        if not processed.joints:
            self.tracking_lost(timestamp_ms=frame.timestamp_ms)
            return self._build_tracking_lost_output(frame, started_ns)

        if not has_hips:
            takeoff_timestamp_ms = self.jump_analyzer.takeoff_timestamp_ms
            if takeoff_timestamp_ms is not None:
                self.squat_analyzer.discard_reps_for_jump(
                    takeoff_timestamp_ms=takeoff_timestamp_ms,
                    landing_timestamp_ms=frame.timestamp_ms,
                )
            self.jump_analyzer.tracking_lost(timestamp_ms=frame.timestamp_ms)
            self.squat_analyzer.tracking_lost()

        raw_flexion_angles = compute_pose_joint_angles(frame)
        # Fallback shoulder elevation relative to vertical down when hips are out of frame
        for side in ("left", "right"):
            shoulder_key = f"{side}_shoulder"
            elbow_key = f"{side}_elbow"
            if (
                shoulder_key not in raw_flexion_angles
                and shoulder_key in processed.joints
                and elbow_key in processed.joints
            ):
                sh = processed.joints[shoulder_key]
                el = processed.joints[elbow_key]
                virtual_hip = Landmark(
                    x=sh.x * frame.image_width,
                    y=(sh.y + 0.3) * frame.image_height,
                    z=sh.z,
                )
                sh_px = Landmark(x=sh.x * frame.image_width, y=sh.y * frame.image_height, z=sh.z)
                el_px = Landmark(x=el.x * frame.image_width, y=el.y * frame.image_height, z=el.z)
                fallback_angle = compute_angle_2d(virtual_hip, sh_px, el_px)
                if math.isfinite(fallback_angle):
                    raw_flexion_angles[shoulder_key] = fallback_angle

        flexion_angles = {
            name: self.angle_filters.setdefault(
                name,
                TimestampEMAFilter(
                    time_constant_ms=self._smoothing_time_constant_ms
                ),
            ).update(angle, frame.timestamp_ms)
            for name, angle in raw_flexion_angles.items()
        }

        def included_angle(name: str) -> float:
            flexion = flexion_angles.get(name)
            if name.endswith("_shoulder"):
                return flexion if flexion is not None else math.nan
            return 180.0 - flexion if flexion is not None else math.nan

        leg_extension = estimate_leg_extension(processed.joints)
        angles = JointAngles(
            left_knee=included_angle("left_knee"),
            right_knee=included_angle("right_knee"),
            left_elbow=included_angle("left_elbow"),
            right_elbow=included_angle("right_elbow"),
            left_hip=included_angle("left_hip"),
            right_hip=included_angle("right_hip"),
            left_shoulder=included_angle("left_shoulder"),
            right_shoulder=included_angle("right_shoulder"),
            left_wrist=included_angle("left_wrist"),
            right_wrist=included_angle("right_wrist"),
            left_ankle=included_angle("left_ankle"),
            right_ankle=included_angle("right_ankle"),
        )
        joint_rom = self.rom_engine.update(flexion_angles, frame.timestamp_ms)
        previous_takeoff_timestamp_ms = self.jump_analyzer.takeoff_timestamp_ms
        jump_tracking_valid = (
            has_hips
            and "left_ankle" in processed.joints
            and "right_ankle" in processed.joints
        )
        interrupted_jump = not jump_tracking_valid and previous_takeoff_timestamp_ms is not None
        if jump_tracking_valid:
            jump, jump_events = self.jump_analyzer.update(
                timestamp_ms=frame.timestamp_ms,
                left_ankle_y=processed.joints["left_ankle"].y,
                right_ankle_y=processed.joints["right_ankle"].y,
                hip_center_y=processed.hip_center.y,
                left_hip_flexion_deg=flexion_angles.get("left_hip"),
                right_hip_flexion_deg=flexion_angles.get("right_hip"),
                left_knee_flexion_deg=flexion_angles.get("left_knee"),
                right_knee_flexion_deg=flexion_angles.get("right_knee"),
            )
        else:
            if previous_takeoff_timestamp_ms is not None:
                self.squat_analyzer.discard_reps_for_jump(
                    takeoff_timestamp_ms=previous_takeoff_timestamp_ms,
                    landing_timestamp_ms=frame.timestamp_ms,
                )
            self.jump_analyzer.tracking_lost(timestamp_ms=frame.timestamp_ms)
            jump = self.jump_analyzer.metrics
            jump_events = []

        jump_phase_events = {
            event.event_type for event in jump_events
        } & {"takeoff", "landing"}
        squat_angles_valid = (
            has_hips
            and all(
                name in flexion_angles
                for name in (
                    "left_hip",
                    "right_hip",
                    "left_knee",
                    "right_knee",
                )
            )
        )
        if jump.in_air or jump_phase_events or interrupted_jump:
            if "landing" in jump_phase_events:
                if previous_takeoff_timestamp_ms is not None:
                    self.squat_analyzer.discard_reps_for_jump(
                        takeoff_timestamp_ms=previous_takeoff_timestamp_ms,
                        landing_timestamp_ms=frame.timestamp_ms,
                    )
            self.squat_analyzer.tracking_lost()
            squat = self.squat_analyzer.metrics
            squat_events = []
        elif not squat_angles_valid:
            self.squat_analyzer.tracking_lost()
            squat = self.squat_analyzer.metrics
            squat_events = []
        else:
            squat, squat_events = self.squat_analyzer.update(
                timestamp_ms=frame.timestamp_ms,
                left_hip_flexion_deg=flexion_angles["left_hip"],
                right_hip_flexion_deg=flexion_angles["right_hip"],
                left_knee_flexion_deg=flexion_angles["left_knee"],
                right_knee_flexion_deg=flexion_angles["right_knee"],
            )

        knee_values = [
            flexion_angles[name]
            for name in ("left_knee", "right_knee")
            if name in flexion_angles
        ]
        smoothed_knee = sum(knee_values) / len(knee_values) if knee_values else 0.0

        delta_ms = 16.0
        raw_velocity = 0.0
        knee_ang_vel = 0.0
        if self.previous_frame is not None:
            delta_ms = float(processed.timestamp_ms - self.previous_frame.timestamp_ms)
            raw_velocity = compute_vertical_velocity(
                processed.hip_center.y,
                self.previous_frame.hip_center.y,
                delta_ms,
            )
        if self.previous_knee_angle is not None and knee_values:
            knee_ang_vel = compute_angular_velocity(
                smoothed_knee,
                self.previous_knee_angle,
                delta_ms,
            )

        smoothed_velocity = self.velocity_filter.update(raw_velocity, frame.timestamp_ms)

        # Differentiate pushup (horizontal plank) vs upright (bicep curl / shoulder press)
        shoulders = [
            processed.joints[k]
            for k in ("left_shoulder", "right_shoulder")
            if k in processed.joints
        ]
        hips = [
            processed.joints[k]
            for k in ("left_hip", "right_hip")
            if k in processed.joints
        ]
        is_pushup_posture = False
        if shoulders and hips:
            sh_x = sum(s.x for s in shoulders) / len(shoulders)
            sh_y = sum(s.y for s in shoulders) / len(shoulders)
            hp_x = sum(h.x for h in hips) / len(hips)
            hp_y = sum(h.y for h in hips) / len(hips)
            dx = abs(sh_x - hp_x)
            dy = abs(sh_y - hp_y)
            is_pushup_posture = dx > dy * 0.85 or dy < 0.16

        sh_angles = [
            flexion_angles[k]
            for k in ("left_shoulder", "right_shoulder")
            if k in flexion_angles and math.isfinite(flexion_angles[k])
        ]
        mean_shoulder_elev = sum(sh_angles) / len(sh_angles) if sh_angles else 0.0

        exercise_events: list[BiomechEvent] = []
        exercise_sources = {
            "bicep_curl": (
                (flexion_angles.get("left_elbow"), flexion_angles.get("right_elbow"))
                if not is_pushup_posture and mean_shoulder_elev <= 85.0
                else ()
            ),
            "shoulder_press": (
                (
                    flexion_angles.get("left_shoulder"),
                    flexion_angles.get("right_shoulder"),
                )
                if not is_pushup_posture
                else ()
            ),
            "pushup": (
                (flexion_angles.get("left_elbow"), flexion_angles.get("right_elbow"))
                if is_pushup_posture
                else ()
            ),
        }
        for exercise_name, values in exercise_sources.items():
            if exercise_name not in self.active_exercises:
                continue
            valid_values = [value for value in values if value is not None and math.isfinite(value)]
            angle = sum(valid_values) / len(valid_values) if valid_values else None
            if angle is None:
                continue
            _, _, new_events = self.upper_body_analyzers[exercise_name].update(
                timestamp_ms=frame.timestamp_ms,
                angle_deg=angle,
            )
            exercise_events.extend(new_events)

        events = squat_events + jump_events + exercise_events
        accelerations = [
            abs(metric.angular_acceleration_deg_s2)
            for metric in joint_rom.values()
        ]
        mean_acceleration = (
            sum(accelerations) / len(accelerations) if accelerations else 0.0
        )

        output = PipelineOutput(
            timestamp_ms=processed.timestamp_ms,
            frame_id=processed.frame_id,
            confidence=processed.confidence,
            angles=angles,
            metrics=FrameMetrics(
                leg_extension=leg_extension,
                vertical_velocity=smoothed_velocity,
                knee_angular_velocity=knee_ang_vel,
                smoothed_knee_angle=smoothed_knee,
                last_flight_time_ms=jump.flight_time_ms,
                last_jump_height_m=jump.estimated_height_m,
            ),
            events=events,
            in_air=jump.in_air,
            squat_count=squat.repetition_count,
            jump_count=jump.repetition_count,
            joint_rom=joint_rom,
            squat=squat,
            jump=jump,
            movement_quality=MovementQualityMetrics(
                knee_asymmetry_deg=abs(
                    flexion_angles.get("left_knee", 0.0)
                    - flexion_angles.get("right_knee", 0.0)
                ),
                hip_asymmetry_deg=abs(
                    flexion_angles.get("left_hip", 0.0)
                    - flexion_angles.get("right_hip", 0.0)
                ),
                mean_absolute_angular_acceleration_deg_s2=mean_acceleration,
                movement_smoothness_score=1.0 / (1.0 + mean_acceleration / 1000.0),
                tracking_confidence=processed.confidence,
                squat_duration_consistency=self.squat_analyzer.duration_consistency(),
            ),
            exercise_counts={
                name: analyzer.repetition_count
                for name, analyzer in self.upper_body_analyzers.items()
            },
            exercise_states={
                name: (
                    analyzer.state if name in self.active_exercises else "disabled"
                )
                for name, analyzer in self.upper_body_analyzers.items()
            },
        )
        processing_latency_ms = (
            time.perf_counter_ns() - started_ns
        ) / 1_000_000.0
        output.metrics.processing_latency_ms = processing_latency_ms
        output.metrics.processing_fps = (
            1000.0 / processing_latency_ms if processing_latency_ms > 0.0 else 0.0
        )

        self.previous_frame = processed
        if knee_values:
            self.previous_knee_angle = smoothed_knee
        self.frame_buffer.append(output)
        return output

    def _build_tracking_lost_output(
        self,
        frame: PoseFrame,
        started_ns: int,
    ) -> PipelineOutput:
        output = PipelineOutput(
            timestamp_ms=frame.timestamp_ms,
            frame_id=frame.frame_id,
            confidence=0.0,
            angles=JointAngles(
                left_knee=math.nan,
                right_knee=math.nan,
                left_elbow=math.nan,
                right_elbow=math.nan,
                left_hip=math.nan,
                right_hip=math.nan,
                left_shoulder=math.nan,
                right_shoulder=math.nan,
                left_wrist=math.nan,
                right_wrist=math.nan,
                left_ankle=math.nan,
                right_ankle=math.nan,
            ),
            metrics=FrameMetrics(
                leg_extension=math.nan,
                vertical_velocity=math.nan,
                knee_angular_velocity=math.nan,
                smoothed_knee_angle=math.nan,
                last_flight_time_ms=self.jump_analyzer.metrics.flight_time_ms,
                last_jump_height_m=self.jump_analyzer.metrics.estimated_height_m,
            ),
            events=[],
            in_air=self.jump_analyzer.metrics.in_air,
            squat_count=self.squat_analyzer.repetition_count,
            jump_count=self.jump_analyzer.metrics.repetition_count,
            joint_rom={},
            squat=self.squat_analyzer.metrics,
            jump=self.jump_analyzer.metrics,
            movement_quality=MovementQualityMetrics(),
            exercise_counts={
                name: analyzer.repetition_count
                for name, analyzer in self.upper_body_analyzers.items()
            },
            exercise_states={
                name: (
                    analyzer.state if name in self.active_exercises else "disabled"
                )
                for name, analyzer in self.upper_body_analyzers.items()
            },
        )
        latency_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
        output.metrics.processing_latency_ms = latency_ms
        output.metrics.processing_fps = 1000.0 / latency_ms if latency_ms > 0.0 else 0.0
        self.frame_buffer.append(output)
        return output

    def reset(self) -> None:
        self.squat_analyzer.reset()
        self.jump_analyzer.reset()
        self.rom_engine.reset()
        for analyzer in self.upper_body_analyzers.values():
            analyzer.reset()
        self.velocity_filter.reset()
        for angle_filter in self.angle_filters.values():
            angle_filter.reset()
        self.angle_filters.clear()
        self.previous_frame = None
        self.previous_knee_angle = None
        self._last_timestamp_ms = None
        self.frame_buffer.clear()

    def tracking_lost(self, *, timestamp_ms: int | None = None) -> None:
        self.squat_analyzer.tracking_lost()
        self.jump_analyzer.tracking_lost(timestamp_ms=timestamp_ms)
        self.rom_engine.tracking_lost()
        for analyzer in self.upper_body_analyzers.values():
            analyzer.tracking_lost(timestamp_ms=timestamp_ms)
        self.velocity_filter.reset()
        for angle_filter in self.angle_filters.values():
            angle_filter.reset()
        self.previous_frame = None
        self.previous_knee_angle = None

    def get_recent_frames(self) -> list[PipelineOutput]:
        return list(self.frame_buffer)
