from __future__ import annotations

import math
from dataclasses import dataclass

from biomechanics.models import JointROMMetrics


@dataclass(frozen=True, slots=True)
class ROMReference:
    minimum_deg: float
    maximum_deg: float


# Informational maximum excursion references from the assignment's ROM table.
# They are not diagnosis thresholds.
ROM_REFERENCES: dict[str, ROMReference] = {
    "shoulder": ROMReference(0.0, 180.0),
    "elbow": ROMReference(0.0, 150.0),
    "wrist": ROMReference(0.0, 80.0),
    "hip": ROMReference(0.0, 120.0),
    "knee": ROMReference(0.0, 135.0),
    "ankle": ROMReference(0.0, 70.0),
}


class JointROMEngine:
    """Bounded-memory, timestamp-aware joint ROM and derivative accumulator."""

    def __init__(
        self,
        references: dict[str, ROMReference] | None = None,
        *,
        minimum_confidence: float = 0.3,
    ) -> None:
        if (
            not math.isfinite(minimum_confidence)
            or not 0.0 <= minimum_confidence <= 1.0
        ):
            raise ValueError("minimum_confidence must be in [0, 1]")
        self.references = references or ROM_REFERENCES
        self.minimum_confidence = minimum_confidence
        self._states: dict[str, dict[str, float | int | None]] = {}

    def update(
        self,
        angles_deg: dict[str, float],
        timestamp_ms: int,
        confidence: dict[str, float] | None = None,
    ) -> dict[str, JointROMMetrics]:
        if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int) or timestamp_ms < 0:
            raise ValueError("timestamp_ms must be a non-negative integer")
        for name, angle in angles_deg.items():
            if not math.isfinite(angle):
                continue
            if confidence is not None:
                joint_confidence = confidence.get(name, 0.0)
                if (
                    not math.isfinite(joint_confidence)
                    or not 0.0 <= joint_confidence <= 1.0
                    or joint_confidence < self.minimum_confidence
                ):
                    continue

            state = self._states.setdefault(
                name,
                {
                    "count": 0,
                    "sum": 0.0,
                    "minimum": angle,
                    "maximum": angle,
                    "previous_angle": None,
                    "previous_velocity": 0.0,
                    "previous_timestamp": None,
                    "velocity": 0.0,
                    "acceleration": 0.0,
                },
            )
            previous_angle = state["previous_angle"]
            previous_timestamp = state["previous_timestamp"]
            if (
                previous_timestamp is not None
                and timestamp_ms <= int(previous_timestamp)
            ):
                raise ValueError(
                    "ROM timestamps must increase strictly for each joint"
                )
            velocity = 0.0
            acceleration = 0.0
            if previous_angle is not None and previous_timestamp is not None:
                delta_s = (timestamp_ms - int(previous_timestamp)) / 1000.0
                if delta_s > 0.0:
                    velocity = (angle - float(previous_angle)) / delta_s
                    acceleration = (
                        velocity - float(state["previous_velocity"])
                    ) / delta_s

            state["count"] = int(state["count"]) + 1
            state["sum"] = float(state["sum"]) + angle
            state["minimum"] = min(float(state["minimum"]), angle)
            state["maximum"] = max(float(state["maximum"]), angle)
            state["previous_angle"] = angle
            state["previous_timestamp"] = timestamp_ms
            state["previous_velocity"] = velocity
            state["velocity"] = velocity
            state["acceleration"] = acceleration

        return self.snapshot()

    def snapshot(self) -> dict[str, JointROMMetrics]:
        output: dict[str, JointROMMetrics] = {}
        for name, state in self._states.items():
            minimum = float(state["minimum"])
            maximum = float(state["maximum"])
            measured_rom = maximum - minimum
            joint = name.rsplit("_", 1)[-1]
            reference = self.references.get(joint)
            if reference is None:
                status = "reference_unavailable"
            elif measured_rom < reference.minimum_deg:
                status = "below_reference"
            elif measured_rom > reference.maximum_deg:
                status = "above_reference"
            else:
                status = "within_reference"
            output[name] = JointROMMetrics(
                current_angle_deg=float(state["previous_angle"]),
                minimum_angle_deg=minimum,
                maximum_angle_deg=maximum,
                range_of_motion_deg=measured_rom,
                average_angle_deg=float(state["sum"]) / int(state["count"]),
                angular_velocity_deg_s=float(state["velocity"]),
                angular_acceleration_deg_s2=float(state["acceleration"]),
                rom_status=status,
            )
        return output

    def reset(self) -> None:
        self._states.clear()

    def tracking_lost(self) -> None:
        for state in self._states.values():
            state["previous_timestamp"] = None
            state["previous_velocity"] = 0.0
            state["velocity"] = 0.0
            state["acceleration"] = 0.0
