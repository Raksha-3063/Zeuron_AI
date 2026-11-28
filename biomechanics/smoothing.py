from __future__ import annotations

import math


class MovingAverageFilter:
    """Simple sliding-window filter (intentionally naive for baseline comparison)."""

    def __init__(self, window_size: int = 5) -> None:
        self.window_size = window_size
        self._samples: list[float] = []

    def update(self, value: float, timestamp_ms: int | None = None) -> float:
        del timestamp_ms
        self._samples.append(value)
        if len(self._samples) > self.window_size:
            self._samples.pop(0)
        return sum(self._samples) / len(self._samples)

    def reset(self) -> None:
        self._samples.clear()


class TimestampEMAFilter:
    """Low-latency EMA whose smoothing factor adapts to elapsed frame time."""

    def __init__(self, *, time_constant_ms: float = 80.0) -> None:
        if not math.isfinite(time_constant_ms) or time_constant_ms <= 0.0:
            raise ValueError("time_constant_ms must be finite and positive")
        self.time_constant_ms = time_constant_ms
        self._value: float | None = None
        self._timestamp_ms: int | None = None

    def update(self, value: float, timestamp_ms: int) -> float:
        if (
            isinstance(timestamp_ms, bool)
            or not isinstance(timestamp_ms, int)
            or timestamp_ms < 0
        ):
            raise ValueError("timestamp_ms must be a non-negative integer")
        if not math.isfinite(value):
            return self._value if self._value is not None else math.nan
        if self._value is None or self._timestamp_ms is None:
            self._value = value
            self._timestamp_ms = timestamp_ms
            return value

        delta_ms = timestamp_ms - self._timestamp_ms
        if delta_ms <= 0:
            return self._value
        alpha = 1.0 - math.exp(-delta_ms / self.time_constant_ms)
        self._value += alpha * (value - self._value)
        self._timestamp_ms = timestamp_ms
        return self._value

    def reset(self) -> None:
        self._value = None
        self._timestamp_ms = None
