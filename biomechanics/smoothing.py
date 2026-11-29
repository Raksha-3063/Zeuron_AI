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


class OneEuroFilter:
    """Speed-adaptive low-pass filter: high smoothing when still, low lag when moving."""

    def __init__(
        self,
        *,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0.0 or d_cutoff <= 0.0 or beta < 0.0:
            raise ValueError("min_cutoff and d_cutoff must be positive, beta non-negative")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev_ms: int | None = None

    @staticmethod
    def _smoothing_factor(dt_s: float, cutoff: float) -> float:
        r = 2.0 * math.pi * cutoff * dt_s
        return r / (r + 1.0)

    def update(self, value: float, timestamp_ms: int) -> float:
        if not math.isfinite(value):
            return self._x_prev if self._x_prev is not None else math.nan
        if self._x_prev is None or self._t_prev_ms is None:
            self._x_prev = value
            self._dx_prev = 0.0
            self._t_prev_ms = timestamp_ms
            return value

        dt_s = (timestamp_ms - self._t_prev_ms) / 1000.0
        if dt_s <= 0.0:
            return self._x_prev

        a_d = self._smoothing_factor(dt_s, self.d_cutoff)
        dx = (value - self._x_prev) / dt_s
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._smoothing_factor(dt_s, cutoff)
        x_hat = a * value + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev_ms = timestamp_ms
        return x_hat

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev_ms = None
