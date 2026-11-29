"""Stream local video through MediaPipe Pose Landmarker and the biomechanics engine."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Iterator

from biomechanics.models import Landmark, PoseFrame

TimingCallback = Callable[[int, str, float], None]


def mediapipe_result_to_pose_frame(
    result: Any,
    *,
    timestamp_ms: int,
    frame_id: int,
    image_width: int,
    image_height: int,
) -> PoseFrame:
    """Convert a result, including empty detections and absent world landmarks."""
    raw_landmarks = result.pose_landmarks[0] if getattr(result, "pose_landmarks", None) else []
    raw_world = (
        result.pose_world_landmarks[0]
        if getattr(result, "pose_world_landmarks", None)
        else []
    )

    landmarks = [
        Landmark(
            x=float(lm.x),
            y=float(lm.y),
            z=float(getattr(lm, "z", 0.0)),
            visibility=float(getattr(lm, "visibility", 1.0) or 0.0),
            presence=float(getattr(lm, "presence", 1.0) or 0.0),
        )
        for lm in raw_landmarks
    ]
    world_landmarks = [
        Landmark(
            x=float(lm.x),
            y=float(lm.y),
            z=float(getattr(lm, "z", 0.0)),
            visibility=float(getattr(lm, "visibility", 1.0) or 0.0),
            presence=float(getattr(lm, "presence", 1.0) or 0.0),
        )
        for lm in raw_world
    ]

    return PoseFrame(
        timestamp_ms=timestamp_ms,
        frame_id=frame_id,
        landmarks=landmarks,
        world_landmarks=world_landmarks,
        image_width=image_width,
        image_height=image_height,
    )


def extract_frames_from_video(
    video_path: Path,
    model_path: Path,
    *,
    timing_callback: TimingCallback | None = None,
) -> Iterator[PoseFrame]:
    """Stream PoseFrame objects from a recorded video using MediaPipe Pose Landmarker."""
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe video extraction requires OpenCV and mediapipe. "
            "Install the vision dependencies with: pip install -r requirements.txt"
        ) from exc

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Pose Landmarker model not found: {model_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {video_path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Video has invalid dimensions: {video_path}")
        if not math.isfinite(fps) or fps <= 0.0:
            raise RuntimeError(f"Video has invalid frame rate: {video_path}")

        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
        )

        frame_id = 0
        previous_timestamp_ms = -1
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                frame_start_ns = time.perf_counter_ns()
                if timing_callback is not None:
                    timing_callback(frame_id, "frame_start_ns", float(frame_start_ns))
                read_started_ns = time.perf_counter_ns()
                ok, bgr_frame = cap.read()
                if not ok:
                    break
                if timing_callback is not None:
                    timing_callback(
                        frame_id,
                        "video_decode_ms",
                        (time.perf_counter_ns() - read_started_ns) / 1_000_000.0,
                    )

                timestamp_ms = max(
                    int(round(frame_id * 1000.0 / fps)),
                    previous_timestamp_ms + 1,
                )
                previous_timestamp_ms = timestamp_ms

                preprocess_started_ns = time.perf_counter_ns()
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                if timing_callback is not None:
                    timing_callback(
                        frame_id,
                        "inference_preprocess_ms",
                        (time.perf_counter_ns() - preprocess_started_ns)
                        / 1_000_000.0,
                    )
                inference_started_ns = time.perf_counter_ns()
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                if timing_callback is not None:
                    timing_callback(
                        frame_id,
                        "mediapipe_inference_ms",
                        (time.perf_counter_ns() - inference_started_ns)
                        / 1_000_000.0,
                    )

                yield mediapipe_result_to_pose_frame(
                    result,
                    timestamp_ms=timestamp_ms,
                    frame_id=frame_id,
                    image_width=width,
                    image_height=height,
                )
                frame_id += 1
    finally:
        cap.release()


def save_frames_jsonl(
    frames: Iterator[PoseFrame],
    out_path: Path,
    *,
    timing_callback: TimingCallback | None = None,
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for frame in frames:
            write_started_ns = time.perf_counter_ns()
            fh.write(json.dumps(frame.to_dict()) + "\n")
            if timing_callback is not None:
                timing_callback(
                    frame.frame_id,
                    "trace_write_ms",
                    (time.perf_counter_ns() - write_started_ns) / 1_000_000.0,
                )
                timing_callback(
                    frame.frame_id,
                    "frame_end_ns",
                    float(time.perf_counter_ns()),
                )
            count += 1
    return count


def load_frames_jsonl(jsonl_path: Path) -> list[PoseFrame]:
    frames: list[PoseFrame] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            frames.append(PoseFrame.from_dict(json.loads(line)))
    return frames


def render_pose_frames(
    video_path: Path,
    frames: Iterator[PoseFrame],
    out_path: Path,
    *,
    display: bool = False,
    timing_callback: TimingCallback | None = None,
    active_exercises: frozenset[str] | set[str] | None = None,
) -> Iterator[PoseFrame]:
    """Render a legible two-table overlay and yield processed pose records."""
    import cv2

    from biomechanics.pipeline import PipelineManager

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video for rendering: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if source_width <= 0 or source_height <= 0:
        cap.release()
        raise RuntimeError(f"Video has invalid dimensions: {video_path}")
    render_scale = 2
    width = source_width * render_scale
    height = source_height * render_scale

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create rendered video: {out_path}")

    connections = [
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
        (25, 27), (26, 28), (27, 29), (28, 30), (29, 31),
        (30, 32), (27, 31), (28, 32),
    ]
    pipeline = PipelineManager(active_exercises=active_exercises)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = min(0.52, max(0.38, height / 900.0))
    text_thickness = 1
    line_step = max(16, round(font_scale * 38))
    margin = max(10, round(width * 0.025))

    def draw_table(
        image: Any,
        *,
        x: int,
        y: int,
        panel_width: int,
        title: str,
        rows: list[tuple[str, str]],
    ) -> None:
        header_height = line_step + 8
        row_height = line_step
        panel_height = header_height + row_height * len(rows) + 10
        top = max(6, min(y, height - panel_height - 6))
        right = min(width - 6, x + panel_width)
        left = max(6, right - panel_width)
        overlay = image.copy()
        cv2.rectangle(
            overlay,
            (left, top),
            (right, top + panel_height),
            (18, 24, 32),
            -1,
        )
        cv2.addWeighted(overlay, 0.88, image, 0.12, 0.0, image)
        cv2.rectangle(
            image,
            (left, top),
            (right, top + panel_height),
            (90, 110, 125),
            1,
        )
        title_y = top + line_step
        cv2.putText(
            image,
            title,
            (left + 8, title_y),
            font,
            font_scale,
            (0, 230, 255),
            text_thickness,
            cv2.LINE_AA,
        )
        cv2.line(
            image,
            (left + 6, top + header_height),
            (right - 6, top + header_height),
            (90, 110, 125),
            1,
            cv2.LINE_AA,
        )
        value_column_x = left + int(panel_width * 0.60)
        for index, (label, value) in enumerate(rows):
            baseline = top + header_height + (index + 1) * row_height
            cv2.putText(
                image,
                label,
                (left + 8, baseline),
                font,
                font_scale,
                (225, 232, 238),
                text_thickness,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                value,
                (value_column_x, baseline),
                font,
                font_scale,
                (255, 255, 255),
                text_thickness,
                cv2.LINE_AA,
            )

    try:
        for frame in frames:
            render_decode_started_ns = time.perf_counter_ns()
            ok, image = cap.read()
            if not ok:
                break
            if timing_callback is not None:
                timing_callback(
                    frame.frame_id,
                    "render_video_decode_ms",
                    (time.perf_counter_ns() - render_decode_started_ns)
                    / 1_000_000.0,
                )
            render_started_ns = time.perf_counter_ns()
            image = cv2.resize(
                image,
                (width, height),
                interpolation=cv2.INTER_CUBIC,
            )

            for lm in frame.landmarks:
                if (
                    not math.isfinite(lm.x)
                    or not math.isfinite(lm.y)
                    or lm.visibility < 0.3
                    or lm.presence < 0.3
                ):
                    continue
                cv2.circle(
                    image,
                    (round(lm.x * width), round(lm.y * height)),
                    max(2, round(render_scale * 2)),
                    (50, 80, 255),
                    -1,
                    lineType=cv2.LINE_AA,
                )
            for start_idx, end_idx in connections:
                if start_idx >= len(frame.landmarks) or end_idx >= len(frame.landmarks):
                    continue
                start = frame.landmarks[start_idx]
                end = frame.landmarks[end_idx]
                if (
                    min(start.visibility, end.visibility, start.presence, end.presence)
                    < 0.3
                    or not all(math.isfinite(value) for value in (start.x, start.y, end.x, end.y))
                ):
                    continue
                cv2.line(
                    image,
                    (round(start.x * width), round(start.y * height)),
                    (round(end.x * width), round(end.y * height)),
                    (60, 220, 100),
                    max(1, render_scale),
                    lineType=cv2.LINE_AA,
                )

            pre_engine_render_ns = time.perf_counter_ns() - render_started_ns
            engine_started_ns = time.perf_counter_ns()
            output = pipeline.process_frame(frame)
            if timing_callback is not None:
                timing_callback(
                    frame.frame_id,
                    "biomechanics_ms",
                    (time.perf_counter_ns() - engine_started_ns) / 1_000_000.0,
                )
                timing_callback(
                    frame.frame_id,
                    "pipeline_history_frames",
                    float(len(pipeline.frame_buffer)),
                )
            post_engine_render_started_ns = time.perf_counter_ns()
            left_rows = [
                ("Knee L", _format_angle(output.joint_rom.get("left_knee"))),
                ("Knee R", _format_angle(output.joint_rom.get("right_knee"))),
                ("Hip L", _format_angle(output.joint_rom.get("left_hip"))),
                ("Hip R", _format_angle(output.joint_rom.get("right_hip"))),
                ("Elbow L", _format_angle(output.joint_rom.get("left_elbow"))),
                ("Elbow R", _format_angle(output.joint_rom.get("right_elbow"))),
                ("Shoulder L", _format_angle(output.joint_rom.get("left_shoulder"))),
                ("Shoulder R", _format_angle(output.joint_rom.get("right_shoulder"))),
            ]
            right_rows = [
                ("Squats", str(output.squat_count)),
                ("Jumps", str(output.jump_count)),
                (
                    "Pushups",
                    str(output.exercise_counts.get("pushup", 0))
                    if output.exercise_states.get("pushup") != "disabled"
                    else "Disabled",
                ),
                (
                    "Bicep curls",
                    str(output.exercise_counts.get("bicep_curl", 0))
                    if output.exercise_states.get("bicep_curl") != "disabled"
                    else "Disabled",
                ),
                (
                    "Shoulder press",
                    str(output.exercise_counts.get("shoulder_press", 0))
                    if output.exercise_states.get("shoulder_press") != "disabled"
                    else "Disabled",
                ),
                ("Phase", output.squat.state.title()),
                ("In air", "Yes" if output.in_air else "No"),
                (
                    "Y velocity",
                    f"{output.metrics.vertical_velocity:.2f}/s"
                    if math.isfinite(output.metrics.vertical_velocity)
                    else "--",
                ),
                ("Latency", f"{output.metrics.processing_latency_ms:.2f} ms"),
                ("Core FPS", f"{output.metrics.processing_fps:.0f} FPS"),
            ]
            panel_width = int(width * 0.43)
            table_height = line_step * (len(right_rows) + 1) + 18
            table_y = height - table_height - margin
            draw_table(
                image,
                x=margin,
                y=table_y,
                panel_width=panel_width,
                title="JOINT ANGLES",
                rows=left_rows,
            )
            draw_table(
                image,
                x=width - panel_width - margin,
                y=table_y,
                panel_width=panel_width,
                title="ACTIVITY",
                rows=right_rows,
            )
            if not frame.landmarks:
                cv2.putText(
                    image,
                    "TRACKING LOST",
                    (margin, max(24, height // 2)),
                    font,
                    font_scale,
                    (50, 80, 255),
                    text_thickness,
                    cv2.LINE_AA,
                )

            writer.write(image)
            if timing_callback is not None:
                timing_callback(
                    frame.frame_id,
                    "render_ms",
                    (
                        pre_engine_render_ns
                        + time.perf_counter_ns()
                        - post_engine_render_started_ns
                    )
                    / 1_000_000.0,
                )
            if display:
                cv2.imshow("Zeuron biomechanics", image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            yield frame
    finally:
        close_frames = getattr(frames, "close", None)
        if callable(close_frames):
            close_frames()
        cap.release()
        writer.release()
        if display:
            cv2.destroyWindow("Zeuron biomechanics")


def _format_angle(metric: Any) -> str:
    if metric is None or not math.isfinite(metric.current_angle_deg):
        return "--"
    return f"{metric.current_angle_deg:.1f} deg"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MediaPipe Pose Landmarker on video.")
    parser.add_argument("--video", type=Path, required=True, help="Path to recorded video")
    parser.add_argument("--model", type=Path, required=True, help="Path to .task model")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/recorded_session.jsonl"),
        help="Output JSONL trace path",
    )
    parser.add_argument(
        "--render",
        type=Path,
        help="Optional output MP4 with pose skeleton, joint angles, and rep counters",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Display the rendered stream while processing (press q to stop)",
    )
    parser.add_argument(
        "--exercise",
        choices=("bicep_curl", "shoulder_press", "pushup"),
        action="append",
        default=[],
        help="Enable an upper-body repetition detector; repeat to enable multiple modes",
    )
    args = parser.parse_args()

    if args.display and not args.render:
        parser.error("--display requires --render")
    frames = extract_frames_from_video(args.video, args.model)
    if args.render:
        frames = render_pose_frames(
            args.video,
            frames,
            args.render,
            display=args.display,
            active_exercises=frozenset(args.exercise),
        )

    total = save_frames_jsonl(frames, args.out)
    print(f"Saved {total} PoseFrame records to {args.out}")


if __name__ == "__main__":
    main()
