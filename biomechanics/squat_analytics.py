from __future__ import annotations

import math
from dataclasses import dataclass

from biomechanics.models import BiomechEvent, SquatMetrics


@dataclass(frozen=True, slots=True)
class FlexionRange:
    hip_min: float
    hip_max: float
    knee_min: float
    knee_max: float

    def __post_init__(self) -> None:
        values = (self.hip_min, self.hip_max, self.knee_min, self.knee_max)
        if not all(math.isfinite(value) and 0.0 <= value <= 180.0 for value in values):
            raise ValueError("flexion ranges must be finite angles in [0, 180]")
        if self.hip_min > self.hip_max or self.knee_min > self.knee_max:
            raise ValueError("flexion range minimum must not exceed its maximum")


@dataclass(frozen=True, slots=True)
class SquatThresholds:
    start_flexion_deg: float = 30.0
    return_flexion_deg: float = 25.0
    bottom_tolerance_deg: float = 5.0

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(value) and value >= 0.0
            for value in (
                self.start_flexion_deg,
                self.return_flexion_deg,
                self.bottom_tolerance_deg,
            )
        ):
            raise ValueError("squat thresholds must be finite and non-negative")
        if self.start_flexion_deg <= self.return_flexion_deg:
            raise ValueError("start_flexion_deg must exceed return_flexion_deg")
        if self.bottom_tolerance_deg == 0.0:
            raise ValueError("bottom_tolerance_deg must be positive")


DEFAULT_DEPTH_RANGES: dict[str, FlexionRange] = {
    "quarter": FlexionRange(40.0, 60.0, 40.0, 60.0),
    "half": FlexionRange(70.0, 90.0, 70.0, 90.0),
    "parallel": FlexionRange(90.0, 100.0, 90.0, 110.0),
    "deep": FlexionRange(110.0, 130.0, 120.0, 150.0),
}


def classify_squat_depth(
    hip_flexion_deg: float,
    knee_flexion_deg: float,
    ranges: dict[str, FlexionRange] | None = None,
) -> str:
    """Classify depth only when both joints fall inside the configured bands."""
    for label in ("deep", "parallel", "half", "quarter"):
        bounds = (ranges or DEFAULT_DEPTH_RANGES)[label]
        if (
            bounds.hip_min <= hip_flexion_deg <= bounds.hip_max
            and bounds.knee_min <= knee_flexion_deg <= bounds.knee_max
        ):
            return label
    return "unclassified"


class SquatAnalyzer:
    """Tracks squat reps and per-rep depth/timing independently of joint ROM."""

    def __init__(
        self,
        *,
        thresholds: SquatThresholds | None = None,
        depth_ranges: dict[str, FlexionRange] | None = None,
    ) -> None:
        self.thresholds = thresholds or SquatThresholds()
        self.depth_ranges = depth_ranges or DEFAULT_DEPTH_RANGES
        self.repetition_count = 0
        self.state = "standing"
        self._active = False
        self._start_ms = 0
        self._bottom_ms: int | None = None
        self._ascent_start_ms: int | None = None
        self._max_hip = 0.0
        self._max_knee = 0.0
        self._min_hip = math.inf
        self._min_knee = math.inf
        self._velocity_sum = 0.0
        self._velocity_samples = 0
        self._previous_flexion: float | None = None
        self._previous_timestamp: int | None = None
        self._durations_ms: list[float] = []
        self._rep_intervals: list[tuple[int, int, float]] = []
        self.metrics = SquatMetrics()

    def update(
        self,
        *,
        timestamp_ms: int,
        left_hip_flexion_deg: float,
        right_hip_flexion_deg: float,
        left_knee_flexion_deg: float,
        right_knee_flexion_deg: float,
    ) -> tuple[SquatMetrics, list[BiomechEvent]]:
        hip = (left_hip_flexion_deg + right_hip_flexion_deg) / 2.0
        knee = (left_knee_flexion_deg + right_knee_flexion_deg) / 2.0
        if not all(math.isfinite(value) for value in (hip, knee)):
            return self.metrics, []
        if timestamp_ms < 0 or (
            self._previous_timestamp is not None
            and timestamp_ms <= self._previous_timestamp
        ):
            raise ValueError("squat timestamps must be non-negative and increasing")

        events: list[BiomechEvent] = []
        if self._active or self.repetition_count == 0:
            self.metrics = SquatMetrics(
                repetition_count=self.repetition_count,
                classification=classify_squat_depth(hip, knee, self.depth_ranges),
                maximum_hip_flexion_deg=self._max_hip if self._active else hip,
                maximum_knee_flexion_deg=self._max_knee if self._active else knee,
                left_right_knee_difference_deg=abs(
                    left_knee_flexion_deg - right_knee_flexion_deg
                ),
                left_right_hip_difference_deg=abs(
                    left_hip_flexion_deg - right_hip_flexion_deg
                ),
            )

        combined_flexion = hip + knee
        movement_delta = 0.0
        if (
            self._previous_flexion is not None
            and self._previous_timestamp is not None
        ):
            delta_ms = timestamp_ms - self._previous_timestamp
            if delta_ms > 0:
                movement_delta = combined_flexion - self._previous_flexion
                self._velocity_sum += abs(
                    movement_delta
                ) / (delta_ms / 1000.0)
                self._velocity_samples += 1

        if not self._active and min(hip, knee) >= self.thresholds.start_flexion_deg:
            self._active = True
            self.state = "descending"
            self._start_ms = timestamp_ms
            self._max_hip = hip
            self._max_knee = knee
            self._min_hip = 0.0
            self._min_knee = 0.0
            self._bottom_ms = timestamp_ms
            self._ascent_start_ms = None
            self._velocity_sum = 0.0
            self._velocity_samples = 0

        if self._active:
            was_new_peak = hip > self._max_hip or knee > self._max_knee
            if hip > self._max_hip or knee > self._max_knee:
                self._bottom_ms = timestamp_ms
            self._max_hip = max(self._max_hip, hip)
            self._max_knee = max(self._max_knee, knee)
            self._min_hip = min(self._min_hip, hip)
            self._min_knee = min(self._min_knee, knee)

            if (
                self._ascent_start_ms is None
                and hip <= self._max_hip - self.thresholds.bottom_tolerance_deg
                and knee <= self._max_knee - self.thresholds.bottom_tolerance_deg
            ):
                self._ascent_start_ms = timestamp_ms
                self.state = "ascending"
            elif self._ascent_start_ms is None:
                if movement_delta > 0.1 or was_new_peak:
                    self.state = "descending"
                else:
                    self.state = "bottom"

            if max(hip, knee) <= self.thresholds.return_flexion_deg:
                end_ms = timestamp_ms
                bottom_ms = self._bottom_ms or self._start_ms
                descent_ms = max(0, bottom_ms - self._start_ms)
                ascent_ms = max(0, end_ms - bottom_ms)
                duration_ms = max(0, end_ms - self._start_ms)
                self.repetition_count += 1
                self.state = "standing"
                self._durations_ms.append(float(duration_ms))
                self._rep_intervals.append(
                    (self._start_ms, end_ms, float(duration_ms))
                )
                if len(self._durations_ms) > 100:
                    self._durations_ms.pop(0)
                    self._rep_intervals.pop(0)
                classification = classify_squat_depth(
                    self._max_hip, self._max_knee, self.depth_ranges
                )
                self.metrics = SquatMetrics(
                    repetition_count=self.repetition_count,
                    classification=classification,
                    maximum_hip_flexion_deg=self._max_hip,
                    maximum_knee_flexion_deg=self._max_knee,
                    descent_time_ms=float(descent_ms),
                    ascent_time_ms=float(ascent_ms),
                    total_rep_duration_ms=float(duration_ms),
                    hip_rom_deg=max(0.0, self._max_hip - self._min_hip),
                    knee_rom_deg=max(0.0, self._max_knee - self._min_knee),
                    squat_velocity_deg_s=(
                        self._velocity_sum / self._velocity_samples
                        if self._velocity_samples
                        else 0.0
                    ),
                    bottom_position_duration_ms=float(
                        max(0, (self._ascent_start_ms or bottom_ms) - bottom_ms)
                    ),
                    left_right_knee_difference_deg=abs(
                        left_knee_flexion_deg - right_knee_flexion_deg
                    ),
                    left_right_hip_difference_deg=abs(
                        left_hip_flexion_deg - right_hip_flexion_deg
                    ),
                )
                events.append(
                    BiomechEvent(
                        event_type="squat_rep",
                        timestamp_ms=timestamp_ms,
                        metadata={
                            "duration_ms": duration_ms,
                            "max_hip_flexion_deg": self._max_hip,
                            "max_knee_flexion_deg": self._max_knee,
                            "classification": classification,
                        },
                    )
                )
                self._active = False

        self.metrics.state = self.state
        self._previous_flexion = combined_flexion
        self._previous_timestamp = timestamp_ms
        return self.metrics, events

    def duration_consistency(self) -> float:
        if len(self._durations_ms) < 2:
            return 0.0
        mean = sum(self._durations_ms) / len(self._durations_ms)
        if mean <= 0.0:
            return 0.0
        variance = sum((value - mean) ** 2 for value in self._durations_ms) / len(
            self._durations_ms
        )
        coefficient_of_variation = math.sqrt(variance) / mean
        return 1.0 / (1.0 + coefficient_of_variation)

    def reset(self) -> None:
        self.__init__(thresholds=self.thresholds, depth_ranges=self.depth_ranges)

    def discard_reps_for_jump(
        self,
        *,
        takeoff_timestamp_ms: int,
        landing_timestamp_ms: int,
        preparation_window_ms: int = 600,
    ) -> int:
        """Remove squat reps overlapping a jump's preparation/airborne interval."""
        interval_start = takeoff_timestamp_ms - preparation_window_ms
        retained = [
            rep for rep in self._rep_intervals
            if rep[1] < interval_start or rep[0] > landing_timestamp_ms
        ]
        discarded = len(self._rep_intervals) - len(retained)
        if discarded:
            self._rep_intervals = retained
            self._durations_ms = [rep[2] for rep in retained]
            self.repetition_count = max(0, self.repetition_count - discarded)
            self.metrics = SquatMetrics(
                repetition_count=self.repetition_count,
                state=self.state,
            )
        if self._active and self._start_ms <= landing_timestamp_ms:
            self._active = False
            self.state = "standing"
            self.metrics = SquatMetrics(
                repetition_count=self.repetition_count,
                state=self.state,
            )
        return discarded

    def tracking_lost(self) -> None:
        self._active = False
        self.state = "standing"
        self._bottom_ms = None
        self._ascent_start_ms = None
        self._previous_flexion = None
        self._previous_timestamp = None
        self.metrics = SquatMetrics(
            repetition_count=self.repetition_count,
            state=self.state,
        )
