from __future__ import annotations

from dataclasses import dataclass

from biomechanics.kinematics import estimate_jump_height_m
from biomechanics.models import BiomechEvent


@dataclass(frozen=True)
class DetectorThresholds:
    takeoff_velocity: float = -0.12
    landing_velocity: float = 0.18
    min_airtime_ms: int = 80
    squat_flexion_deg: float = 150.0
    squat_reset_deg: float = 165.0


class RepJumpDetector:
    """Legacy single-signal detector retained for compatibility.

    The active ``PipelineManager`` uses ``SquatAnalyzer`` and ``JumpAnalyzer``
    instead, since this API cannot represent bilateral landmarks or landing
    position relative to a grounded reference.
    """

    def __init__(self, thresholds: DetectorThresholds | None = None) -> None:
        self.thresholds = thresholds or DetectorThresholds()
        self.in_air: bool = False
        self.takeoff_time_ms: int = 0
        self.last_landing_time_ms: int = 0
        self.last_flight_time_ms: float = 0.0
        self.last_jump_height_m: float = 0.0

        self.in_squat: bool = False
        self.squat_start_ms: int = 0
        self.min_squat_knee_deg: float = 180.0
        self.squat_count: int = 0
        self.jump_count: int = 0

    def update(
        self,
        *,
        timestamp_ms: int,
        vertical_velocity: float,
        hip_height: float,
        knee_angle_deg: float,
    ) -> list[BiomechEvent]:
        events: list[BiomechEvent] = []

        if not self.in_air and vertical_velocity <= self.thresholds.takeoff_velocity:
            self.in_air = True
            self.takeoff_time_ms = timestamp_ms
            events.append(
                BiomechEvent(
                    event_type="takeoff",
                    timestamp_ms=timestamp_ms,
                    metadata={"hip_height": hip_height},
                )
            )

        if self.in_air and vertical_velocity >= self.thresholds.landing_velocity:
            airtime_ms = timestamp_ms - self.takeoff_time_ms
            if airtime_ms >= self.thresholds.min_airtime_ms:
                jump_height_m = estimate_jump_height_m(float(airtime_ms))
                self.jump_count += 1
                self.last_flight_time_ms = float(airtime_ms)
                self.last_jump_height_m = jump_height_m
                events.append(
                    BiomechEvent(
                        event_type="landing",
                        timestamp_ms=timestamp_ms,
                        metadata={
                            "airtime_ms": airtime_ms,
                            "jump_height_m": jump_height_m,
                            "hip_height": hip_height,
                        },
                    )
                )
            self.last_landing_time_ms = timestamp_ms
            self.in_air = False

        if not self.in_squat and knee_angle_deg < self.thresholds.squat_flexion_deg:
            self.in_squat = True
            self.squat_start_ms = timestamp_ms
            self.min_squat_knee_deg = knee_angle_deg
        elif self.in_squat:
            self.min_squat_knee_deg = min(self.min_squat_knee_deg, knee_angle_deg)
            if knee_angle_deg >= self.thresholds.squat_reset_deg:
                self.in_squat = False
                self.squat_count += 1
                events.append(
                    BiomechEvent(
                        event_type="squat_rep",
                        timestamp_ms=timestamp_ms,
                        metadata={
                            "duration_ms": timestamp_ms - self.squat_start_ms,
                            "min_knee_deg": self.min_squat_knee_deg,
                        },
                    )
                )

        return events
