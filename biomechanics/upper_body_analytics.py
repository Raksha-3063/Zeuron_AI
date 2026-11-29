from __future__ import annotations

import math
from dataclasses import dataclass

from biomechanics.models import BiomechEvent


@dataclass(frozen=True, slots=True)
class ExerciseThresholds:
    start_angle_deg: float
    peak_angle_deg: float
    hysteresis_deg: float = 5.0
    minimum_rep_duration_ms: int = 150
    maximum_tracking_gap_ms: int = 250

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(value) and 0.0 <= value <= 180.0
            for value in (self.start_angle_deg, self.peak_angle_deg)
        ):
            raise ValueError("exercise angle thresholds must be in [0, 180]")
        if self.peak_angle_deg <= self.start_angle_deg:
            raise ValueError("peak_angle_deg must exceed start_angle_deg")
        if (
            not math.isfinite(self.hysteresis_deg)
            or self.hysteresis_deg <= 0.0
            or self.minimum_rep_duration_ms < 0
            or self.maximum_tracking_gap_ms <= 0
        ):
            raise ValueError("exercise hysteresis and durations must be positive")


class ExerciseRepAnalyzer:
    """Counts a configurable low-angle -> peak-angle -> low-angle cycle."""

    def __init__(
        self,
        exercise_name: str,
        thresholds: ExerciseThresholds,
    ) -> None:
        self.exercise_name = exercise_name
        self.thresholds = thresholds
        self.repetition_count = 0
        self.state = "waiting_for_start"
        self._start_timestamp_ms: int | None = None
        self._last_timestamp_ms: int | None = None

    def update(
        self,
        *,
        timestamp_ms: int,
        angle_deg: float | None,
    ) -> tuple[int, str, list[BiomechEvent]]:
        if (
            isinstance(timestamp_ms, bool)
            or not isinstance(timestamp_ms, int)
            or timestamp_ms < 0
            or (
                self._last_timestamp_ms is not None
                and timestamp_ms <= self._last_timestamp_ms
            )
        ):
            raise ValueError("exercise timestamps must be non-negative and increasing")
        events: list[BiomechEvent] = []
        if angle_deg is None or not math.isfinite(angle_deg):
            self.tracking_lost(timestamp_ms=timestamp_ms)
            return self.repetition_count, self.state, events

        if (
            self._last_timestamp_ms is not None
            and timestamp_ms - self._last_timestamp_ms
            > self.thresholds.maximum_tracking_gap_ms
        ):
            self._start_timestamp_ms = None
            self.state = "waiting_for_start"

        if self.state == "waiting_for_start":
            if angle_deg <= self.thresholds.start_angle_deg:
                self._start_timestamp_ms = timestamp_ms
                self.state = "ready"
        elif self.state == "ready":
            if angle_deg >= self.thresholds.peak_angle_deg:
                self.state = "peak"
            elif angle_deg >= self.thresholds.start_angle_deg + self.thresholds.hysteresis_deg:
                self.state = "lifting"
        elif self.state == "lifting":
            if angle_deg >= self.thresholds.peak_angle_deg:
                self.state = "peak"
            elif angle_deg <= self.thresholds.start_angle_deg:
                self.state = "ready"
                self._start_timestamp_ms = timestamp_ms
        elif self.state == "peak":
            if angle_deg <= self.thresholds.start_angle_deg:
                start_ms = self._start_timestamp_ms
                duration_ms = timestamp_ms - start_ms if start_ms is not None else 0
                self.state = "ready"
                self._start_timestamp_ms = timestamp_ms
                if duration_ms >= self.thresholds.minimum_rep_duration_ms:
                    self.repetition_count += 1
                    events.append(
                        BiomechEvent(
                            event_type=f"{self.exercise_name}_rep",
                            timestamp_ms=timestamp_ms,
                            metadata={"duration_ms": duration_ms},
                        )
                    )

        self._last_timestamp_ms = timestamp_ms
        return self.repetition_count, self.state, events

    def tracking_lost(self, *, timestamp_ms: int | None = None) -> None:
        if (
            timestamp_ms is not None
            and self._last_timestamp_ms is not None
            and timestamp_ms - self._last_timestamp_ms
            <= self.thresholds.maximum_tracking_gap_ms
        ):
            return
        self._start_timestamp_ms = None
        self._last_timestamp_ms = timestamp_ms
        self.state = "waiting_for_start"

    def reset(self) -> None:
        self.repetition_count = 0
        self.state = "waiting_for_start"
        self._start_timestamp_ms = None
        self._last_timestamp_ms = None
