from __future__ import annotations

import math
from typing import Literal

from biomechanics.models import JointAngles, Landmark, PoseFrame


def distance_2d(a: Landmark, b: Landmark) -> float:
    dx = a.x - b.x
    dy = a.y - b.y
    return math.sqrt(dx * dx + dy * dy)


def dot_2d(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * bx + ay * by


def magnitude_2d(x: float, y: float) -> float:
    return math.sqrt(x * x + y * y)


def normalize_angle_degrees(angle: float) -> float:
    if angle < 0.0:
        return angle + 360.0
    if angle > 360.0:
        return angle - 360.0
    return angle


def compute_angle_2d(point_a: Landmark, point_b: Landmark, point_c: Landmark) -> float:
    if not all(
        math.isfinite(value)
        for point in (point_a, point_b, point_c)
        for value in (point.x, point.y)
    ):
        return math.nan
    ab_x = point_a.x - point_b.x
    ab_y = point_a.y - point_b.y
    cb_x = point_c.x - point_b.x
    cb_y = point_c.y - point_b.y

    denominator = magnitude_2d(ab_x, ab_y) * magnitude_2d(cb_x, cb_y)
    if not math.isfinite(denominator) or denominator <= 1e-12:
        return math.nan
    cosine = dot_2d(ab_x, ab_y, cb_x, cb_y) / denominator
    radians = math.acos(max(-1.0, min(1.0, cosine)))
    return normalize_angle_degrees(math.degrees(radians))


def compute_angle_3d(point_a: Landmark, point_b: Landmark, point_c: Landmark) -> float:
    if not all(
        math.isfinite(value)
        for point in (point_a, point_b, point_c)
        for value in (point.x, point.y, point.z)
    ):
        return math.nan
    ab = (point_a.x - point_b.x, point_a.y - point_b.y, point_a.z - point_b.z)
    cb = (point_c.x - point_b.x, point_c.y - point_b.y, point_c.z - point_b.z)
    dot = sum(a * b for a, b in zip(ab, cb))
    magnitude_ab = math.sqrt(sum(value * value for value in ab))
    magnitude_cb = math.sqrt(sum(value * value for value in cb))
    denominator = magnitude_ab * magnitude_cb
    if not math.isfinite(denominator) or denominator <= 1e-12:
        return math.nan
    cosine = dot / denominator
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def compute_joint_angles(joints: dict[str, Landmark]) -> JointAngles:
    def angle(first: str, vertex: str, last: str) -> float:
        if any(name not in joints for name in (first, vertex, last)):
            return math.nan
        return compute_angle_2d(joints[first], joints[vertex], joints[last])

    return JointAngles(
        left_knee=angle("left_hip", "left_knee", "left_ankle"),
        right_knee=angle("right_hip", "right_knee", "right_ankle"),
        left_elbow=angle("left_shoulder", "left_elbow", "left_wrist"),
        right_elbow=angle("right_shoulder", "right_elbow", "right_wrist"),
        left_hip=angle("left_shoulder", "left_hip", "left_knee"),
        right_hip=angle("right_shoulder", "right_hip", "right_knee"),
        left_shoulder=math.nan,
        right_shoulder=math.nan,
        left_wrist=math.nan,
        right_wrist=math.nan,
        left_ankle=math.nan,
        right_ankle=math.nan,
    )


def compute_pose_joint_angles(
    frame: PoseFrame,
    *,
    minimum_visibility: float = 0.3,
    minimum_presence: float = 0.3,
    coordinate_space: Literal["auto", "image", "world"] = "auto",
) -> dict[str, float]:
    """Return joint flexion proxies using an explicit image or world coordinate set.

    ``auto`` prefers world landmarks whenever any are supplied. It uses
    normalized image landmarks only when world landmarks are absent, never as
    a per-joint fallback for an incomplete world pose. These geometric
    elbow, wrist, hip, and knee flexion are computed as 180 degrees minus
    their included angle. Shoulder elevation uses the shoulder-to-hip and
    shoulder-to-elbow angle; its interpretation is flexion in a sagittal view
    and abduction in a frontal view. These are geometric proxies, not clinical
    measurements of axial rotation or camera-independent joint motion.
    """
    if coordinate_space not in ("auto", "image", "world"):
        raise ValueError(f"Unsupported coordinate_space: {coordinate_space}")
    if not all(
        math.isfinite(value) and 0.0 <= value <= 1.0
        for value in (minimum_visibility, minimum_presence)
    ):
        raise ValueError("visibility and presence thresholds must be in [0, 1]")
    use_world = coordinate_space == "world" or (
        coordinate_space == "auto" and bool(frame.world_landmarks)
    )
    landmarks = frame.world_landmarks if use_world else frame.landmarks
    angle_fn = compute_angle_3d if use_world else compute_angle_2d

    triplets = {
        "left_shoulder": (23, 11, 13),
        "right_shoulder": (24, 12, 14),
        "left_elbow": (11, 13, 15),
        "right_elbow": (12, 14, 16),
        "left_wrist": (13, 15, 19),
        "right_wrist": (14, 16, 20),
        "left_hip": (11, 23, 25),
        "right_hip": (12, 24, 26),
        "left_knee": (23, 25, 27),
        "right_knee": (24, 26, 28),
        "left_ankle": (25, 27, 31),
        "right_ankle": (26, 28, 32),
    }

    angles: dict[str, float] = {}
    for name, (first, vertex, last) in triplets.items():
        if max(first, vertex, last) >= len(landmarks):
            continue
        points = (landmarks[first], landmarks[vertex], landmarks[last])
        if any(
            not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0
            for point in points
            for confidence in (point.visibility, point.presence)
        ):
            continue
        if (
            min(point.visibility for point in points) < minimum_visibility
            or min(point.presence for point in points) < minimum_presence
        ):
            continue
        if not use_world:
            points = tuple(
                Landmark(
                    x=point.x * frame.image_width,
                    y=point.y * frame.image_height,
                    z=point.z,
                    visibility=point.visibility,
                    presence=point.presence,
                )
                for point in points
            )
        angle = angle_fn(*points)
        if not math.isfinite(angle):
            continue
        if name.endswith(("_elbow", "_hip", "_knee", "_wrist")):
            angle = 180.0 - angle
        angles[name] = angle
    return angles


def compute_pose_shoulder_abduction(
    frame: PoseFrame,
    *,
    minimum_visibility: float = 0.3,
    minimum_presence: float = 0.3,
    coordinate_space: Literal["image", "world"] = "image",
) -> dict[str, float]:
    """Return shoulder elevation relative to the trunk for a frontal camera view.

    The same 2D landmark geometry represents flexion in a sagittal view and
    abduction in a frontal view; the camera plane must be known by the caller.
    """
    if coordinate_space not in ("image", "world"):
        raise ValueError(f"Unsupported coordinate_space: {coordinate_space}")
    if not all(
        math.isfinite(value) and 0.0 <= value <= 1.0
        for value in (minimum_visibility, minimum_presence)
    ):
        raise ValueError("visibility and presence thresholds must be in [0, 1]")
    use_world = coordinate_space == "world"
    landmarks = frame.world_landmarks if use_world else frame.landmarks
    angle_fn = compute_angle_3d if use_world else compute_angle_2d
    result: dict[str, float] = {}
    for side, shoulder_index, hip_index, elbow_index in (
        ("left", 11, 23, 13),
        ("right", 12, 24, 14),
    ):
        indices = (hip_index, shoulder_index, elbow_index)
        if max(indices) >= len(landmarks):
            continue
        points = tuple(landmarks[index] for index in indices)
        if any(
            not math.isfinite(value)
            for point in points
            for value in (
                point.x,
                point.y,
                point.z,
                point.visibility,
                point.presence,
            )
        ):
            continue
        if any(
            not 0.0 <= confidence <= 1.0
            for point in points
            for confidence in (point.visibility, point.presence)
        ):
            continue
        if (
            min(point.visibility for point in points) < minimum_visibility
            or min(point.presence for point in points) < minimum_presence
        ):
            continue
        if not use_world:
            points = tuple(
                Landmark(
                    x=point.x * frame.image_width,
                    y=point.y * frame.image_height,
                    z=point.z,
                    visibility=point.visibility,
                    presence=point.presence,
                )
                for point in points
            )
        angle = angle_fn(*points)
        if math.isfinite(angle):
            result[f"{side}_shoulder"] = angle
    return result


def estimate_leg_extension(joints: dict[str, Landmark]) -> float:
    required = ("left_hip", "left_ankle", "right_hip", "right_ankle")
    if any(name not in joints for name in required):
        return math.nan
    if any(
        not math.isfinite(value)
        for name in required
        for value in (joints[name].x, joints[name].y)
    ):
        return math.nan
    left = distance_2d(joints["left_hip"], joints["left_ankle"])
    right = distance_2d(joints["right_hip"], joints["right_ankle"])
    return (left + right) / 2.0
