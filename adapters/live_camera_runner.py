from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp

from adapters.mediapipe_video_runner import mediapipe_result_to_pose_frame
from biomechanics.jump_analytics import JumpAnalyzer
from biomechanics.models import Landmark, PoseFrame
from biomechanics.pipeline import PipelineManager
from biomechanics.smoothing import OneEuroFilter
from biomechanics.squat_analytics import SquatAnalyzer, SquatThresholds


class _LandmarkSmoother:
    """Applies One-Euro smoothing to 2D and 3D landmarks to remove jitter without lag."""

    def __init__(self, *, min_cutoff: float = 1.2, beta: float = 0.06) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self._filters: dict[tuple[str, int, int], OneEuroFilter] = {}

    def _smooth_list(
        self, prefix: str, lms: list[Landmark], timestamp_ms: int
    ) -> list[Landmark]:
        out: list[Landmark] = []
        for idx, lm in enumerate(lms):
            if lm.visibility < 0.25 or lm.presence < 0.25:
                out.append(lm)
                continue
            fx = self._filters.setdefault(
                (prefix, idx, 0),
                OneEuroFilter(min_cutoff=self.min_cutoff, beta=self.beta),
            )
            fy = self._filters.setdefault(
                (prefix, idx, 1),
                OneEuroFilter(min_cutoff=self.min_cutoff, beta=self.beta),
            )
            fz = self._filters.setdefault(
                (prefix, idx, 2),
                OneEuroFilter(min_cutoff=self.min_cutoff, beta=self.beta),
            )
            out.append(
                Landmark(
                    x=fx.update(lm.x, timestamp_ms),
                    y=fy.update(lm.y, timestamp_ms),
                    z=fz.update(lm.z, timestamp_ms),
                    visibility=lm.visibility,
                    presence=lm.presence,
                )
            )
        return out

    def smooth(self, frame: PoseFrame) -> PoseFrame:
        if not frame.landmarks:
            self.reset()
            return frame
        return PoseFrame(
            timestamp_ms=frame.timestamp_ms,
            frame_id=frame.frame_id,
            landmarks=self._smooth_list("img", frame.landmarks, frame.timestamp_ms),
            world_landmarks=self._smooth_list(
                "wld", frame.world_landmarks, frame.timestamp_ms
            ),
            image_width=frame.image_width,
            image_height=frame.image_height,
        )

    def reset(self) -> None:
        self._filters.clear()


def _format_angle(metric: Any) -> str:
    if metric is None or not math.isfinite(metric.current_angle_deg):
        return "--"
    return f"{metric.current_angle_deg:.1f} deg"


def run_live_camera(
    camera_id: int | str = 0,
    model_path: Path | str = "models/pose_landmarker_full.task",
    *,
    active_exercises: set[str] | frozenset[str] | None = None,
    output_video_path: Path | None = None,
    output_jsonl_path: Path | None = None,
    window_name: str = "Zeuron AI - Live Biomechanics Streaming",
) -> None:
    model_file = Path(model_path)
    if not model_file.is_file():
        # Try finding lite model or fallback
        if Path("models/pose_landmarker_lite.task").is_file():
            model_file = Path("models/pose_landmarker_lite.task")
        else:
            raise FileNotFoundError(
                f"Pose Landmarker model not found at {model_file}. "
                "Ensure pose_landmarker_full.task is placed in models/ directory."
            )

    # Initialize Camera
    try:
        cam_idx = int(camera_id)
        # Try DirectShow first on Windows for instant startup, fallback to default
        if sys.platform == "win32":
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(cam_idx)
        else:
            cap = cv2.VideoCapture(cam_idx)
    except ValueError:
        # Camera path / RTSP / URL
        cap = cv2.VideoCapture(str(camera_id))

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera {camera_id}. Please check connection or camera permissions."
        )

    # Optimize camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = source_fps if (math.isfinite(source_fps) and source_fps > 5.0) else 30.0

    print("=" * 60)
    print("ZEURON AI - LIVE STREAMING BIOMECHANICS ENGINE")
    print("=" * 60)
    print(f" Camera: {camera_id} ({width}x{height} @ ~{fps:.0f} FPS)")
    print(f" Model:  {model_file}")
    print(" Controls:")
    print("   [Q] or [ESC] : Quit streaming")
    print("   [R]          : Reset all repetition counters to 0")
    print("   [P]          : Toggle Pushup detector ON/OFF")
    print("   [B]          : Toggle Bicep Curl detector ON/OFF")
    print("   [S]          : Toggle Shoulder Press detector ON/OFF")
    print("=" * 60)

    # Active exercises set (all 3 enabled by default; differentiated by posture)
    if active_exercises is None:
        current_active = {"pushup", "bicep_curl", "shoulder_press"}
    else:
        current_active = set(active_exercises)

    # Pipeline manager with live-camera tuned thresholds
    pipeline = PipelineManager(
        active_exercises=current_active,
        smoothing_time_constant_ms=65.0,
    )
    pipeline.jump_analyzer = JumpAnalyzer(
        takeoff_velocity_threshold=0.35,
        landing_velocity_threshold=0.30,
        minimum_flight_time_ms=150,
        landing_height_tolerance=0.08,
    )
    pipeline.squat_analyzer = SquatAnalyzer(
        thresholds=SquatThresholds(
            start_flexion_deg=35.0,
            return_flexion_deg=28.0,
            bottom_tolerance_deg=6.0,
        )
    )
    landmark_smoother = _LandmarkSmoother(min_cutoff=1.2, beta=0.06)

    # Video writer if requested
    writer = None
    if output_video_path is not None:
        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

    # JSONL file if requested
    jsonl_file = None
    if output_jsonl_path is not None:
        output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_file = open(output_jsonl_path, "w", encoding="utf-8")

    # MediaPipe pose skeleton connections
    connections = [
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
        (25, 27), (26, 28), (27, 29), (28, 30), (29, 31),
        (30, 32), (27, 31), (28, 32),
    ]

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_file))
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = min(0.55, max(0.42, height / 1000.0))
    line_step = max(18, round(font_scale * 40))
    margin = max(12, round(width * 0.02))

    def draw_hud_table(
        img: Any,
        *,
        x: int,
        y: int,
        panel_width: int,
        title: str,
        rows: list[tuple[str, str]],
    ) -> None:
        header_height = line_step + 10
        row_height = line_step
        panel_height = header_height + row_height * len(rows) + 8
        top = max(8, min(y, height - panel_height - 8))
        right = min(width - 8, x + panel_width)
        left = max(8, right - panel_width)
        overlay = img.copy()
        cv2.rectangle(
            overlay,
            (left, top),
            (right, top + panel_height),
            (18, 22, 28),
            -1,
        )
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0.0, img)
        cv2.rectangle(
            img,
            (left, top),
            (right, top + panel_height),
            (80, 100, 120),
            1,
        )
        cv2.putText(
            img,
            title,
            (left + 10, top + line_step),
            font,
            font_scale,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.line(
            img,
            (left + 6, top + header_height),
            (right - 6, top + header_height),
            (80, 100, 120),
            1,
            cv2.LINE_AA,
        )
        val_x = left + int(panel_width * 0.58)
        for i, (lbl, val) in enumerate(rows):
            baseline = top + header_height + (i + 1) * row_height - 4
            cv2.putText(
                img,
                lbl,
                (left + 10, baseline),
                font,
                font_scale,
                (210, 220, 230),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                val,
                (val_x, baseline),
                font,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    frame_id = 0
    start_time_s = time.perf_counter()
    last_timestamp_ms = -1

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, width, height)

    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, bgr_frame = cap.read()
                if not ret:
                    print("Camera frame read failed or disconnected.")
                    break

                # Ensure monotonically increasing timestamp in ms
                elapsed_ms = int((time.perf_counter() - start_time_s) * 1000.0)
                timestamp_ms = max(elapsed_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms

                # Inference with MediaPipe
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                # Convert to engine PoseFrame and smooth jitter with One-Euro filter
                raw_pose_frame = mediapipe_result_to_pose_frame(
                    result,
                    timestamp_ms=timestamp_ms,
                    frame_id=frame_id,
                    image_width=width,
                    image_height=height,
                )

                if jsonl_file is not None:
                    jsonl_file.write(json.dumps(raw_pose_frame.to_dict()) + "\n")

                pose_frame = landmark_smoother.smooth(raw_pose_frame)

                # Engine pipeline processing
                output = pipeline.process_frame(pose_frame)

                display_img = bgr_frame

                # Draw skeleton
                for lm in pose_frame.landmarks:
                    if lm.visibility > 0.35 and lm.presence > 0.35:
                        cv2.circle(
                            display_img,
                            (round(lm.x * width), round(lm.y * height)),
                            4,
                            (0, 140, 255),
                            -1,
                            lineType=cv2.LINE_AA,
                        )

                for start_idx, end_idx in connections:
                    if start_idx < len(pose_frame.landmarks) and end_idx < len(pose_frame.landmarks):
                        start_lm = pose_frame.landmarks[start_idx]
                        end_lm = pose_frame.landmarks[end_idx]
                        if min(start_lm.visibility, end_lm.visibility) > 0.35:
                            cv2.line(
                                display_img,
                                (round(start_lm.x * width), round(start_lm.y * height)),
                                (round(end_lm.x * width), round(end_lm.y * height)),
                                (0, 230, 120),
                                2,
                                lineType=cv2.LINE_AA,
                            )

                # Left Panel: Joint Angles
                left_rows = [
                    ("Knee (L)", _format_angle(output.joint_rom.get("left_knee"))),
                    ("Knee (R)", _format_angle(output.joint_rom.get("right_knee"))),
                    ("Hip (L)", _format_angle(output.joint_rom.get("left_hip"))),
                    ("Hip (R)", _format_angle(output.joint_rom.get("right_hip"))),
                    ("Elbow (L)", _format_angle(output.joint_rom.get("left_elbow"))),
                    ("Elbow (R)", _format_angle(output.joint_rom.get("right_elbow"))),
                    ("Shoulder (L)", _format_angle(output.joint_rom.get("left_shoulder"))),
                    ("Shoulder (R)", _format_angle(output.joint_rom.get("right_shoulder"))),
                ]

                # Right Panel: Exercise Reps & Core Stats
                pushup_status = (
                    str(output.exercise_counts.get("pushup", 0))
                    if "pushup" in current_active
                    else "OFF [P]"
                )
                bicep_status = (
                    str(output.exercise_counts.get("bicep_curl", 0))
                    if "bicep_curl" in current_active
                    else "OFF [B]"
                )
                shoulder_status = (
                    str(output.exercise_counts.get("shoulder_press", 0))
                    if "shoulder_press" in current_active
                    else "OFF [S]"
                )

                right_rows = [
                    ("Squats", str(output.squat_count)),
                    ("Jumps", str(output.jump_count)),
                    ("Pushups", pushup_status),
                    ("Bicep Curls", bicep_status),
                    ("Shoulder Press", shoulder_status),
                    ("Squat Phase", output.squat.state.capitalize()),
                    ("In Air", "YES" if output.in_air else "No"),
                    ("Engine FPS", f"{output.metrics.processing_fps:.0f}"),
                    ("Latency", f"{output.metrics.processing_latency_ms:.1f} ms"),
                ]

                panel_w = int(width * 0.40)
                table_h = line_step * (max(len(left_rows), len(right_rows)) + 1) + 24
                table_y = height - table_h - margin - 26

                draw_hud_table(
                    display_img,
                    x=margin,
                    y=table_y,
                    panel_width=panel_w,
                    title="JOINT FLEXION (0=straight)",
                    rows=left_rows,
                )
                draw_hud_table(
                    display_img,
                    x=width - panel_w - margin,
                    y=table_y,
                    panel_width=panel_w,
                    title="EXERCISE REPETITIONS",
                    rows=right_rows,
                )

                # Top tracking status banner
                has_person = len(pose_frame.landmarks) > 0
                has_hips = (
                    has_person
                    and len(pose_frame.landmarks) > 24
                    and pose_frame.landmarks[23].visibility > 0.3
                    and pose_frame.landmarks[24].visibility > 0.3
                )
                if not has_person:
                    status_text = "STATUS: NO PERSON DETECTED"
                    status_color = (0, 0, 220)  # Red
                elif not has_hips:
                    status_text = "STATUS: UPPER BODY ONLY (Step back until hips & knees are in frame)"
                    status_color = (0, 180, 255)  # Orange
                else:
                    status_text = "STATUS: FULL BODY SKELETON ACTIVE"
                    status_color = (0, 230, 100)  # Green

                cv2.rectangle(display_img, (margin, 10), (margin + int(width * 0.75), 36), (15, 20, 25), -1)
                cv2.rectangle(display_img, (margin, 10), (margin + int(width * 0.75), 36), status_color, 1)
                cv2.putText(
                    display_img,
                    status_text,
                    (margin + 10, 28),
                    font,
                    font_scale * 0.9,
                    status_color,
                    1,
                    cv2.LINE_AA,
                )

                # Bottom control guide banner
                banner_text = "[Q]: Quit  |  [R]: Reset  |  [P]: Toggle Pushup  |  [B]: Toggle Curl  |  [S]: Toggle Press"
                cv2.rectangle(
                    display_img,
                    (0, height - 26),
                    (width, height),
                    (10, 14, 18),
                    -1,
                )
                cv2.putText(
                    display_img,
                    banner_text,
                    (margin, height - 8),
                    font,
                    font_scale * 0.85,
                    (180, 200, 210),
                    1,
                    cv2.LINE_AA,
                )

                if writer is not None:
                    writer.write(display_img)

                cv2.imshow(window_name, display_img)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # 'q' or ESC
                    print("Exiting live stream...")
                    break
                elif key in (ord("r"), ord("R")):
                    print("Resetting counters...")
                    pipeline.squat_analyzer.repetition_count = 0
                    pipeline.jump_analyzer.metrics = pipeline.jump_analyzer.metrics.__class__()
                    for analyzer in pipeline.upper_body_analyzers.values():
                        analyzer.reset()
                elif key in (ord("p"), ord("P")):
                    if "pushup" in current_active:
                        current_active.remove("pushup")
                    else:
                        current_active.add("pushup")
                    pipeline.active_exercises = frozenset(current_active)
                    print(f"Active exercises: {current_active}")
                elif key in (ord("b"), ord("B")):
                    if "bicep_curl" in current_active:
                        current_active.remove("bicep_curl")
                    else:
                        current_active.add("bicep_curl")
                    pipeline.active_exercises = frozenset(current_active)
                    print(f"Active exercises: {current_active}")
                elif key in (ord("s"), ord("S")):
                    if "shoulder_press" in current_active:
                        current_active.remove("shoulder_press")
                    else:
                        current_active.add("shoulder_press")
                    pipeline.active_exercises = frozenset(current_active)
                    print(f"Active exercises: {current_active}")

                frame_id += 1

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if jsonl_file is not None:
            jsonl_file.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run real-time biomechanics streaming from live webcam or camera feed."
    )
    parser.add_argument(
        "--camera",
        default="0",
        help="Camera device index (default: 0) or video stream URL",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/pose_landmarker_full.task"),
        help="Path to Pose Landmarker .task model",
    )
    parser.add_argument(
        "--exercise",
        choices=("pushup", "bicep_curl", "shoulder_press"),
        action="append",
        default=None,
        help="Enable upper body repetition detector (can repeat flag). Defaults to all (pushup + bicep_curl + shoulder_press).",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=None,
        help="Optional path to record the rendered live video (e.g. output.mp4)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save session pose landmarks JSONL",
    )
    args = parser.parse_args()

    active = (
        set(args.exercise)
        if args.exercise
        else {"pushup", "bicep_curl", "shoulder_press"}
    )
    run_live_camera(
        camera_id=args.camera,
        model_path=args.model,
        active_exercises=active,
        output_video_path=args.record,
        output_jsonl_path=args.out,
    )


if __name__ == "__main__":
    main()
