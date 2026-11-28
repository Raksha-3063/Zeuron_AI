from __future__ import annotations

import math
from dataclasses import dataclass

from biomechanics.models import Landmark, PoseFrame

# MediaPipe 33-point BlazePose indices
MEDIAPIPE_JOINT_MAP: dict[str, int] = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


@dataclass(slots=True)
class ProcessedFrame:
    timestamp_ms: int
    frame_id: int
    confidence: float
    joints: dict[str, Landmark]
    hip_center: Landmark


def _is_valid_landmark(
    landmark: Landmark,
    *,
    minimum_visibility: float,
    minimum_presence: float,
) -> bool:
    return (
        all(math.isfinite(value) for value in (landmark.x, landmark.y, landmark.z))
        and math.isfinite(landmark.visibility)
        and math.isfinite(landmark.presence)
        and 0.0 <= landmark.visibility <= 1.0
        and 0.0 <= landmark.presence <= 1.0
        and landmark.visibility >= minimum_visibility
        and landmark.presence >= minimum_presence
    )


def map_landmarks_to_joints(
    landmarks: list[Landmark],
    *,
    minimum_visibility: float = 0.3,
    minimum_presence: float = 0.3,
) -> dict[str, Landmark]:
    if not all(
        math.isfinite(value) and 0.0 <= value <= 1.0
        for value in (minimum_visibility, minimum_presence)
    ):
        raise ValueError("visibility and presence thresholds must be in [0, 1]")
    return {
        name: landmarks[index]
        for name, index in MEDIAPIPE_JOINT_MAP.items()
        if index < len(landmarks)
        and _is_valid_landmark(
            landmarks[index],
            minimum_visibility=minimum_visibility,
            minimum_presence=minimum_presence,
        )
    }


def average_confidence(joints: dict[str, Landmark]) -> float:
    values = list(joints.values())
    if not values:
        return 0.0
    return sum(
        min(joint.visibility, joint.presence) for joint in values
    ) / len(values)


def get_hip_center(joints: dict[str, Landmark]) -> Landmark:
    if "left_hip" not in joints or "right_hip" not in joints:
        return Landmark(x=math.nan, y=math.nan, visibility=0.0, presence=0.0)
    left_hip = joints["left_hip"]
    right_hip = joints["right_hip"]
    return Landmark(
        x=(left_hip.x + right_hip.x) / 2.0,
        y=(left_hip.y + right_hip.y) / 2.0,
        z=(left_hip.z + right_hip.z) / 2.0,
        visibility=(left_hip.visibility + right_hip.visibility) / 2.0,
        presence=(left_hip.presence + right_hip.presence) / 2.0,
    )


def preprocess_frame(
    frame: PoseFrame,
    *,
    minimum_visibility: float = 0.3,
    minimum_presence: float = 0.3,
) -> ProcessedFrame:
    joints = map_landmarks_to_joints(
        frame.landmarks,
        minimum_visibility=minimum_visibility,
        minimum_presence=minimum_presence,
    )
    return ProcessedFrame(
        timestamp_ms=frame.timestamp_ms,
        frame_id=frame.frame_id,
        confidence=average_confidence(joints),
        joints=joints,
        hip_center=get_hip_center(joints),
    )
