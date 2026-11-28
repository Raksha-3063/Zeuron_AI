from __future__ import annotations

import math

GRAVITY_MPS2 = 9.81


def compute_vertical_velocity(
    current_y: float,
    previous_y: float,
    delta_ms: float,
) -> float:
    """Return normalized image-y velocity in coordinate units per second."""
    if not all(math.isfinite(value) for value in (current_y, previous_y, delta_ms)):
        return math.nan
    if delta_ms <= 0.0:
        return math.nan
    return (current_y - previous_y) / (delta_ms / 1000.0)


def compute_angular_velocity(
    current_angle_deg: float,
    previous_angle_deg: float,
    delta_ms: float,
) -> float:
    if not all(
        math.isfinite(value)
        for value in (current_angle_deg, previous_angle_deg, delta_ms)
    ):
        return math.nan
    if delta_ms <= 0.0:
        return math.nan
    return (current_angle_deg - previous_angle_deg) / (delta_ms / 1000.0)


def estimate_jump_height_m(flight_time_ms: float) -> float:
    """Flight-time kinematic jump height: h = (g * t^2) / 8."""
    if not math.isfinite(flight_time_ms) or flight_time_ms < 0.0:
        return math.nan
    flight_time_s = flight_time_ms / 1000.0
    return 0.125 * GRAVITY_MPS2 * (flight_time_s**2)
