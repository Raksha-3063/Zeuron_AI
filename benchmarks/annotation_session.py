"""Editable, prediction-independent ground-truth annotation data model."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


class AnnotationSession:
    _EXERCISE_KEYS = {
        "squat": "squat_repetitions",
        "jump": "jump_repetitions",
        "bicep_curl": "bicep_curl_repetitions",
        "shoulder_press": "shoulder_press_repetitions",
    }

    def __init__(self, data: dict[str, Any]) -> None:
        if data.get("schema_version") != 1:
            raise ValueError("Annotation file must use schema_version 1")
        self.data = deepcopy(data)
        self.data.setdefault("squat_repetitions", [])
        self.data.setdefault("jump_repetitions", [])
        self.data.setdefault("bicep_curl_repetitions", [])
        self.data.setdefault("shoulder_press_repetitions", [])
        self.drafts: list[dict[str, Any]] = deepcopy(
            self.data.pop("pending_annotations", [])
        )

    @classmethod
    def empty(
        cls,
        *,
        video_file: str,
        source_fps: float,
        total_frames: int,
    ) -> "AnnotationSession":
        return cls(
            {
                "schema_version": 1,
                "video_file": video_file,
                "source_fps": source_fps,
                "total_frames": total_frames,
                "reviewer": None,
                "reviewed": False,
                "movement_segments": [],
                "squat_repetitions": [],
                "jump_repetitions": [],
                "stationary_segments": [],
                "moving_segments": [],
                "angle_samples": [],
            }
        )

    @property
    def total_frames(self) -> int:
        return int(self.data["total_frames"])

    def _validate_frame(self, frame: int) -> None:
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise ValueError("Frame number must be an integer")
        if frame < 0 or frame >= self.total_frames:
            raise ValueError(f"Frame must be in [0, {self.total_frames - 1}]")

    def begin_squat(self, start_frame: int) -> None:
        self._validate_frame(start_frame)
        if any(item["type"] == "squat" for item in self.drafts):
            raise ValueError("Complete or remove the pending squat before starting another")
        self.drafts.append(
            {
                "type": "squat",
                "start_frame": start_frame,
                "bottom_frame": None,
                "end_frame": None,
            }
        )

    def mark_squat_bottom(self, frame: int) -> None:
        self._set_draft_frame("squat", "bottom_frame", frame)

    def complete_squat(self, end_frame: int) -> None:
        draft = self._find_draft("squat")
        self._set_ordered_frame(draft, "end_frame", end_frame)
        event = {
            "start_frame": draft["start_frame"],
            "end_frame": draft["end_frame"],
        }
        if draft["bottom_frame"] is not None:
            event["bottom_frame"] = draft["bottom_frame"]
        self.data["squat_repetitions"].append(event)
        self.drafts.remove(draft)

    def begin_jump(self, takeoff_frame: int) -> None:
        self._validate_frame(takeoff_frame)
        if any(item["type"] == "jump" for item in self.drafts):
            raise ValueError("Complete or remove the pending jump before starting another")
        self.drafts.append(
            {
                "type": "jump",
                "takeoff_frame": takeoff_frame,
                "landing_frame": None,
            }
        )

    def complete_jump(self, landing_frame: int) -> None:
        draft = self._find_draft("jump")
        self._set_ordered_frame(draft, "landing_frame", landing_frame)
        self.data["jump_repetitions"].append(
            {
                "takeoff_frame": draft["takeoff_frame"],
                "landing_frame": draft["landing_frame"],
            }
        )
        self.drafts.remove(draft)

    def begin_upper_body_rep(self, exercise: str, start_frame: int) -> None:
        if exercise not in ("bicep_curl", "shoulder_press"):
            raise ValueError(f"Unsupported upper-body exercise: {exercise}")
        self._begin_repetition(exercise, "start_frame", start_frame)

    def complete_upper_body_rep(self, exercise: str, end_frame: int) -> None:
        draft = self._find_draft(exercise)
        self._set_ordered_frame(draft, "end_frame", end_frame)
        self.data[self._EXERCISE_KEYS[exercise]].append(
            {"start_frame": draft["start_frame"], "end_frame": draft["end_frame"]}
        )
        self.drafts.remove(draft)

    def _begin_repetition(self, event_type: str, field: str, frame: int) -> None:
        self._validate_frame(frame)
        if any(item["type"] == event_type for item in self.drafts):
            raise ValueError(
                f"Complete or remove the pending {event_type} before starting another"
            )
        self.drafts.append({"type": event_type, field: frame})

    def _find_draft(self, event_type: str) -> dict[str, Any]:
        for draft in self.drafts:
            if draft["type"] == event_type:
                return draft
        raise ValueError(f"No pending {event_type} annotation")

    def _set_draft_frame(self, event_type: str, field: str, frame: int) -> None:
        self._set_ordered_frame(self._find_draft(event_type), field, frame)

    def _set_ordered_frame(
        self, event: dict[str, Any], field: str, frame: int
    ) -> None:
        self._validate_frame(frame)
        if event.get("type") == "jump" or "takeoff_frame" in event:
            order = ("takeoff_frame", "landing_frame")
        elif event.get("type") == "squat" or "bottom_frame" in event:
            order = ("start_frame", "bottom_frame", "end_frame")
        elif event.get("type") in ("bicep_curl", "shoulder_press") or "start_frame" in event:
            order = ("start_frame", "end_frame")
        else:
            raise ValueError("Annotation has no supported frame fields")
        position = order.index(field)
        previous_frames = [
            event.get(name) for name in order[:position] if event.get(name) is not None
        ]
        next_frames = [
            event.get(name)
            for name in order[position + 1 :]
            if event.get(name) is not None
        ]
        if previous_frames and frame < max(previous_frames):
            raise ValueError("Event frames must be in chronological order")
        if next_frames and frame > min(next_frames):
            raise ValueError("Event frames must be in chronological order")
        event[field] = frame

    def update_event(
        self,
        event_type: str,
        index: int,
        field: str,
        frame: int,
        *,
        draft: bool = False,
    ) -> None:
        collection = self.drafts if draft else self._completed_events(event_type)
        event = collection[index]
        if draft and event["type"] != event_type:
            raise ValueError("Selected draft has a different event type")
        if not draft:
            event["type"] = event_type
        allowed = (
            {"start_frame", "bottom_frame", "end_frame"}
            if event_type == "squat"
            else (
                {"takeoff_frame", "landing_frame"}
                if event_type == "jump"
                else {"start_frame", "end_frame"}
            )
        )
        if field not in allowed:
            raise ValueError(f"{field} is not valid for {event_type}")
        self._set_ordered_frame(event, field, frame)
        if not draft:
            event.pop("type", None)

    def _completed_events(self, event_type: str) -> list[dict[str, Any]]:
        try:
            return self.data[self._EXERCISE_KEYS[event_type]]
        except KeyError as error:
            raise ValueError(f"Unsupported event type: {event_type}") from error

    def remove_event(self, event_type: str, index: int, *, draft: bool = False) -> None:
        if draft:
            if self.drafts[index]["type"] != event_type:
                raise ValueError("Selected draft has a different event type")
            del self.drafts[index]
        else:
            del self._completed_events(event_type)[index]

    def export(self, *, reviewer: str, reviewed: bool) -> dict[str, Any]:
        reviewer = reviewer.strip()
        if reviewed and not reviewer:
            raise ValueError("Enter a reviewer name before marking annotations reviewed")
        result = deepcopy(self.data)
        result["reviewer"] = reviewer or None
        result["reviewed"] = reviewed
        if reviewed and self.drafts:
            raise ValueError("Complete or remove pending event annotations before review")
        if self.drafts:
            result["pending_annotations"] = deepcopy(self.drafts)
        return result
