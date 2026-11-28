from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from adapters.mediapipe_video_runner import extract_frames_from_video


class VideoRunnerTests(unittest.TestCase):
    def test_inference_failure_releases_capture_and_closes_landmarker(self) -> None:
        class FakeCapture:
            released = False

            def isOpened(self) -> bool:
                return True

            def get(self, property_id: int) -> float:
                return {
                    1: 640.0,
                    2: 480.0,
                    3: 30.0,
                }[property_id]

            def read(self) -> tuple[bool, object]:
                return True, object()

            def release(self) -> None:
                self.released = True

        class FakeLandmarker:
            closed = False

            def __enter__(self) -> "FakeLandmarker":
                return self

            def __exit__(self, *_: object) -> None:
                self.closed = True

            def detect_for_video(self, *_: object) -> object:
                raise RuntimeError("injected inference failure")

        capture = FakeCapture()
        landmarker = FakeLandmarker()
        cv2 = SimpleNamespace(
            VideoCapture=lambda _: capture,
            CAP_PROP_FRAME_WIDTH=1,
            CAP_PROP_FRAME_HEIGHT=2,
            CAP_PROP_FPS=3,
            COLOR_BGR2RGB=4,
            cvtColor=lambda image, _: image,
        )
        pose_landmarker = SimpleNamespace(
            create_from_options=lambda _: landmarker,
        )
        mediapipe = SimpleNamespace(
            tasks=SimpleNamespace(
                BaseOptions=lambda **_: object(),
                vision=SimpleNamespace(
                    PoseLandmarker=pose_landmarker,
                    PoseLandmarkerOptions=lambda **_: object(),
                    RunningMode=SimpleNamespace(VIDEO=object()),
                ),
            ),
            Image=lambda **_: object(),
            ImageFormat=SimpleNamespace(SRGB=object()),
        )

        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "video.mp4"
            model_path = Path(directory) / "model.task"
            video_path.touch()
            model_path.touch()
            with patch.dict(sys.modules, {"cv2": cv2, "mediapipe": mediapipe}):
                with self.assertRaisesRegex(RuntimeError, "injected inference failure"):
                    list(extract_frames_from_video(video_path, model_path))

        self.assertTrue(capture.released)
        self.assertTrue(landmarker.closed)

    def test_missing_video_fails_before_capture_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "missing.mp4"
            model_path = Path(directory) / "model.task"
            model_path.touch()
            with self.assertRaises(FileNotFoundError):
                list(extract_frames_from_video(video_path, model_path))


if __name__ == "__main__":
    unittest.main()
