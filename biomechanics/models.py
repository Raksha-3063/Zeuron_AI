from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Landmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0
    presence: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Landmark":
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            z=float(data.get("z", 0.0)),
            visibility=float(data.get("visibility", 1.0)),
            presence=float(data.get("presence", 1.0)),
        )


@dataclass(slots=True)
class PoseFrame:
    timestamp_ms: int
    frame_id: int
    landmarks: list[Landmark]
    world_landmarks: list[Landmark] = field(default_factory=list)
    image_width: int = 1280
    image_height: int = 720

    def __post_init__(self) -> None:
        if (
            isinstance(self.timestamp_ms, bool)
            or not isinstance(self.timestamp_ms, int)
            or self.timestamp_ms < 0
        ):
            raise ValueError("timestamp_ms must be a non-negative integer")
        if (
            isinstance(self.frame_id, bool)
            or not isinstance(self.frame_id, int)
            or self.frame_id < 0
        ):
            raise ValueError("frame_id must be a non-negative integer")
        if (
            isinstance(self.image_width, bool)
            or not isinstance(self.image_width, int)
            or self.image_width <= 0
            or isinstance(self.image_height, bool)
            or not isinstance(self.image_height, int)
            or self.image_height <= 0
        ):
            raise ValueError("image_width and image_height must be positive integers")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PoseFrame":
        return cls(
            timestamp_ms=data["timestamp_ms"],
            frame_id=data["frame_id"],
            landmarks=[Landmark.from_dict(lm) for lm in data.get("landmarks", [])],
            world_landmarks=[
                Landmark.from_dict(lm) for lm in data.get("world_landmarks", [])
            ],
            image_width=data.get("image_width", 1280),
            image_height=data.get("image_height", 720),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class JointAngles:
    left_knee: float
    right_knee: float
    left_elbow: float
    right_elbow: float
    left_hip: float
    right_hip: float
    left_shoulder: float = 0.0
    right_shoulder: float = 0.0
    left_wrist: float = 0.0
    right_wrist: float = 0.0
    left_ankle: float = 0.0
    right_ankle: float = 0.0


@dataclass(slots=True)
class JointROMMetrics:
    current_angle_deg: float
    minimum_angle_deg: float
    maximum_angle_deg: float
    range_of_motion_deg: float
    average_angle_deg: float
    angular_velocity_deg_s: float
    angular_acceleration_deg_s2: float
    rom_status: str


@dataclass(slots=True)
class SquatMetrics:
    repetition_count: int = 0
    classification: str = "standing"
    state: str = "standing"
    maximum_hip_flexion_deg: float = 0.0
    maximum_knee_flexion_deg: float = 0.0
    descent_time_ms: float = 0.0
    ascent_time_ms: float = 0.0
    total_rep_duration_ms: float = 0.0
    hip_rom_deg: float = 0.0
    knee_rom_deg: float = 0.0
    squat_velocity_deg_s: float = 0.0
    bottom_position_duration_ms: float = 0.0
    left_right_knee_difference_deg: float = 0.0
    left_right_hip_difference_deg: float = 0.0


@dataclass(slots=True)
class JumpMetrics:
    repetition_count: int = 0
    in_air: bool = False
    flight_time_ms: float = 0.0
    estimated_height_m: float = 0.0
    estimated_takeoff_velocity_m_s: float = 0.0
    landing_knee_angle_deg: float = 0.0
    landing_hip_angle_deg: float = 0.0
    landing_asymmetry_deg: float = 0.0
    jump_duration_ms: float = 0.0


@dataclass(slots=True)
class MovementQualityMetrics:
    knee_asymmetry_deg: float = 0.0
    hip_asymmetry_deg: float = 0.0
    mean_absolute_angular_acceleration_deg_s2: float = 0.0
    movement_smoothness_score: float = 0.0
    tracking_confidence: float = 0.0
    squat_duration_consistency: float = 0.0


@dataclass(slots=True)
class BiomechEvent:
    event_type: str
    timestamp_ms: int
    metadata: dict[str, float | int | str] = field(default_factory=dict)


@dataclass(slots=True)
class FrameMetrics:
    leg_extension: float
    vertical_velocity: float
    knee_angular_velocity: float
    smoothed_knee_angle: float
    last_flight_time_ms: float
    last_jump_height_m: float
    processing_latency_ms: float = 0.0
    processing_fps: float = 0.0


@dataclass(slots=True)
class PipelineOutput:
    timestamp_ms: int
    frame_id: int
    confidence: float
    angles: JointAngles
    metrics: FrameMetrics
    events: list[BiomechEvent]
    in_air: bool
    squat_count: int
    jump_count: int
    joint_rom: dict[str, JointROMMetrics] = field(default_factory=dict)
    squat: SquatMetrics = field(default_factory=SquatMetrics)
    jump: JumpMetrics = field(default_factory=JumpMetrics)
    movement_quality: MovementQualityMetrics = field(
        default_factory=MovementQualityMetrics
    )
    exercise_counts: dict[str, int] = field(default_factory=dict)
    exercise_states: dict[str, str] = field(default_factory=dict)
