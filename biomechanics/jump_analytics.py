from __future__ import annotations

import math

from biomechanics.kinematics import GRAVITY_MPS2
from biomechanics.models import BiomechEvent, JumpMetrics


class JumpAnalyzer:
    """Estimates a jump phase from coordinated ankle and hip vertical motion."""

    def __init__(
        self,
        *,
        takeoff_velocity_threshold: float = 0.1,
        landing_velocity_threshold: float = 0.1,
        minimum_flight_time_ms: int = 100,
        maximum_frame_gap_ms: int = 250,
        landing_height_tolerance: float = 0.06,
        ground_reference_alpha: float = 0.1,
        takeoff_cooldown_ms: int = 250,
    ) -> None:
        if not all(
            math.isfinite(value) and value > 0.0
            for value in (takeoff_velocity_threshold, landing_velocity_threshold)
        ):
            raise ValueError("velocity thresholds must be finite and positive")
        if minimum_flight_time_ms < 0 or maximum_frame_gap_ms <= 0:
            raise ValueError("flight time must be non-negative and frame gap positive")
        if not math.isfinite(landing_height_tolerance) or landing_height_tolerance <= 0.0:
            raise ValueError("landing_height_tolerance must be finite and positive")
        if not 0.0 < ground_reference_alpha <= 1.0:
            raise ValueError("ground_reference_alpha must be in (0, 1]")
        if takeoff_cooldown_ms < 0:
            raise ValueError("takeoff_cooldown_ms must be non-negative")
        self.takeoff_velocity_threshold = takeoff_velocity_threshold
        self.landing_velocity_threshold = landing_velocity_threshold
        self.minimum_flight_time_ms = minimum_flight_time_ms
        self.maximum_frame_gap_ms = maximum_frame_gap_ms
        self.landing_height_tolerance = landing_height_tolerance
        self.ground_reference_alpha = ground_reference_alpha
        self.takeoff_cooldown_ms = takeoff_cooldown_ms
        self.metrics = JumpMetrics()
        self._previous_timestamp_ms: int | None = None
        self._previous_left_ankle_y: float | None = None
        self._previous_right_ankle_y: float | None = None
        self._previous_hip_y: float | None = None
        self._takeoff_timestamp_ms: int | None = None
        self._ground_left_ankle_y: float | None = None
        self._ground_right_ankle_y: float | None = None
        self._last_landing_timestamp_ms: int | None = None

    def update(
        self,
        *,
        timestamp_ms: int,
        left_ankle_y: float,
        right_ankle_y: float,
        hip_center_y: float,
        left_hip_flexion_deg: float | None = None,
        right_hip_flexion_deg: float | None = None,
        left_knee_flexion_deg: float | None = None,
        right_knee_flexion_deg: float | None = None,
    ) -> tuple[JumpMetrics, list[BiomechEvent]]:
        events: list[BiomechEvent] = []
        if not all(
            math.isfinite(value)
            for value in (
                left_ankle_y,
                right_ankle_y,
                hip_center_y,
            )
        ):
            self.tracking_lost(timestamp_ms=timestamp_ms)
            return self.metrics, events

        left_velocity = 0.0
        right_velocity = 0.0
        hip_velocity = 0.0
        if (
            self._previous_timestamp_ms is not None
            and self._previous_left_ankle_y is not None
            and self._previous_right_ankle_y is not None
            and self._previous_hip_y is not None
        ):
            delta_ms = timestamp_ms - self._previous_timestamp_ms
            if delta_ms <= 0:
                return self.metrics, events
            if delta_ms > self.maximum_frame_gap_ms:
                self.tracking_lost()
                self._previous_timestamp_ms = timestamp_ms
                self._previous_left_ankle_y = left_ankle_y
                self._previous_right_ankle_y = right_ankle_y
                self._previous_hip_y = hip_center_y
                return self.metrics, events
            delta_s = delta_ms / 1000.0
            left_velocity = (
                left_ankle_y - self._previous_left_ankle_y
            ) / delta_s
            right_velocity = (
                right_ankle_y - self._previous_right_ankle_y
            ) / delta_s
            hip_velocity = (hip_center_y - self._previous_hip_y) / delta_s

        cooldown_elapsed = (
            self._last_landing_timestamp_ms is None
            or timestamp_ms - self._last_landing_timestamp_ms
            >= self.takeoff_cooldown_ms
        )
        if not self.metrics.in_air and cooldown_elapsed and (
            left_velocity <= -self.takeoff_velocity_threshold
            and right_velocity <= -self.takeoff_velocity_threshold
            and hip_velocity <= -self.takeoff_velocity_threshold
        ):
            self.metrics.in_air = True
            self._takeoff_timestamp_ms = timestamp_ms
            events.append(
                BiomechEvent(
                    event_type="takeoff",
                    timestamp_ms=timestamp_ms,
                    metadata={
                        "left_ankle_velocity_norm_s": left_velocity,
                        "right_ankle_velocity_norm_s": right_velocity,
                        "hip_velocity_norm_s": hip_velocity,
                    },
                )
            )

        near_ground = (
            self._ground_left_ankle_y is not None
            and self._ground_right_ankle_y is not None
            and abs(left_ankle_y - self._ground_left_ankle_y)
            <= self.landing_height_tolerance
            and abs(right_ankle_y - self._ground_right_ankle_y)
            <= self.landing_height_tolerance
        )
        if self.metrics.in_air and near_ground and (
            left_velocity >= self.landing_velocity_threshold
            and right_velocity >= self.landing_velocity_threshold
            and hip_velocity >= self.landing_velocity_threshold
        ):
            takeoff_ms = (
                self._takeoff_timestamp_ms
                if self._takeoff_timestamp_ms is not None
                else timestamp_ms
            )
            flight_time_ms = timestamp_ms - takeoff_ms
            if flight_time_ms >= self.minimum_flight_time_ms:
                self._last_landing_timestamp_ms = timestamp_ms
                flight_time_s = flight_time_ms / 1000.0
                height_m = GRAVITY_MPS2 * flight_time_s**2 / 8.0
                hip_angles = [
                    angle for angle in (left_hip_flexion_deg, right_hip_flexion_deg)
                    if angle is not None and math.isfinite(angle)
                ]
                knee_angles = [
                    angle for angle in (left_knee_flexion_deg, right_knee_flexion_deg)
                    if angle is not None and math.isfinite(angle)
                ]
                hip_angle = sum(hip_angles) / len(hip_angles) if hip_angles else 0.0
                knee_angle = sum(knee_angles) / len(knee_angles) if knee_angles else 0.0
                hip_asymmetry = (
                    abs(left_hip_flexion_deg - right_hip_flexion_deg)
                    if left_hip_flexion_deg is not None
                    and right_hip_flexion_deg is not None
                    else 0.0
                )
                knee_asymmetry = (
                    abs(left_knee_flexion_deg - right_knee_flexion_deg)
                    if left_knee_flexion_deg is not None
                    and right_knee_flexion_deg is not None
                    else 0.0
                )
                asymmetry = knee_asymmetry + hip_asymmetry
                self.metrics = JumpMetrics(
                    repetition_count=self.metrics.repetition_count + 1,
                    in_air=False,
                    flight_time_ms=float(flight_time_ms),
                    estimated_height_m=height_m,
                    estimated_takeoff_velocity_m_s=GRAVITY_MPS2 * flight_time_s / 2.0,
                    landing_knee_angle_deg=knee_angle,
                    landing_hip_angle_deg=hip_angle,
                    landing_asymmetry_deg=asymmetry,
                    jump_duration_ms=float(flight_time_ms),
                )
                events.append(
                    BiomechEvent(
                        event_type="landing",
                        timestamp_ms=timestamp_ms,
                        metadata={
                            "flight_time_ms": flight_time_ms,
                            "jump_height_m": height_m,
                            "landing_knee_angle_deg": knee_angle,
                            "landing_hip_angle_deg": hip_angle,
                            "landing_asymmetry_deg": asymmetry,
                        },
                    )
                )
            else:
                self._last_landing_timestamp_ms = timestamp_ms
                self.metrics.in_air = False
            self._takeoff_timestamp_ms = None

        self._previous_timestamp_ms = timestamp_ms
        self._previous_left_ankle_y = left_ankle_y
        self._previous_right_ankle_y = right_ankle_y
        self._previous_hip_y = hip_center_y
        if not self.metrics.in_air and not any(
            event.event_type == "takeoff" for event in events
        ):
            if self._ground_left_ankle_y is None:
                self._ground_left_ankle_y = left_ankle_y
                self._ground_right_ankle_y = right_ankle_y
            elif (
                abs(left_ankle_y - self._ground_left_ankle_y)
                <= self.landing_height_tolerance
                and abs(right_ankle_y - self._ground_right_ankle_y)
                <= self.landing_height_tolerance
            ):
                alpha = self.ground_reference_alpha
                self._ground_left_ankle_y += alpha * (
                    left_ankle_y - self._ground_left_ankle_y
                )
                self._ground_right_ankle_y += alpha * (
                    right_ankle_y - self._ground_right_ankle_y
                )
        return self.metrics, events

    def tracking_lost(self, *, timestamp_ms: int | None = None) -> None:
        if (
            timestamp_ms is not None
            and self._takeoff_timestamp_ms is not None
            and self._previous_timestamp_ms is not None
            and timestamp_ms - self._previous_timestamp_ms
            <= self.maximum_frame_gap_ms
        ):
            return
        self._previous_timestamp_ms = None
        self._previous_left_ankle_y = None
        self._previous_right_ankle_y = None
        self._previous_hip_y = None
        self._takeoff_timestamp_ms = None
        self.metrics.in_air = False

    @property
    def takeoff_timestamp_ms(self) -> int | None:
        return self._takeoff_timestamp_ms

    def reset(self) -> None:
        self.__init__(
            takeoff_velocity_threshold=self.takeoff_velocity_threshold,
            landing_velocity_threshold=self.landing_velocity_threshold,
            minimum_flight_time_ms=self.minimum_flight_time_ms,
            maximum_frame_gap_ms=self.maximum_frame_gap_ms,
            landing_height_tolerance=self.landing_height_tolerance,
            ground_reference_alpha=self.ground_reference_alpha,
            takeoff_cooldown_ms=self.takeoff_cooldown_ms,
        )
