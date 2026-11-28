"""Local, frame-stepping GUI for manually labeling squat and jump events."""

from __future__ import annotations

import argparse
import base64
import json
import math
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

import cv2

from benchmarks.annotation_session import AnnotationSession


class VideoAnnotationApp:
    def __init__(
        self,
        video_path: Path,
        annotation_path: Path,
        *,
        root: tk.Tk | None = None,
    ) -> None:
        self.video_path = video_path
        self.annotation_path = annotation_path
        self.capture = cv2.VideoCapture(str(video_path))
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(f"Could not open video: {video_path}")

        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        self.total_frames = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(self.fps) or self.fps <= 0 or self.total_frames <= 0:
            self.capture.release()
            raise RuntimeError(f"Video has invalid FPS or frame count: {video_path}")

        video_file = video_path.as_posix()
        if annotation_path.exists():
            try:
                annotation_data = json.loads(
                    annotation_path.read_text(encoding="utf-8")
                )
                if not isinstance(annotation_data, dict):
                    raise ValueError("Annotation file must contain a JSON object")
                if int(annotation_data.get("total_frames", -1)) != self.total_frames:
                    raise ValueError(
                        "Annotation template frame count does not match the video"
                    )
                annotated_fps = float(annotation_data.get("source_fps", 0.0))
                if not math.isclose(
                    annotated_fps, self.fps, rel_tol=0.0, abs_tol=0.01
                ):
                    raise ValueError("Annotation template FPS does not match the video")
                annotated_name = Path(str(annotation_data.get("video_file", ""))).name
                if annotated_name.lower() != video_path.name.lower():
                    raise ValueError(
                        "Annotation template video_file does not match the video"
                    )
                self.session = AnnotationSession(annotation_data)
            except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError):
                self.capture.release()
                raise
        else:
            self.session = AnnotationSession.empty(
                video_file=video_file,
                source_fps=self.fps,
                total_frames=self.total_frames,
            )

        self.root = root or tk.Tk()
        self.root.title(f"Manual event annotations - {video_path.name}")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.current_frame = 0
        self.playing = False
        self._syncing_seek = False
        self.photo: tk.PhotoImage | None = None
        self._event_selection: list[tuple[str, int, bool]] = []

        self._build_ui()
        self.seek_frame(0)
        self.refresh_events()

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main = ttk.Frame(self.root, padding=8)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)

        self.image_label = ttk.Label(main)
        self.image_label.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        panel = ttk.Frame(main)
        panel.grid(row=0, column=1, sticky="nsew")
        panel.columnconfigure(0, weight=1)
        ttk.Label(
            panel,
            text=(
                "Review the original video. These labels are manual; do not copy "
                "engine predictions."
            ),
            wraplength=360,
        ).grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.status_var = tk.StringVar()
        ttk.Label(panel, textvariable=self.status_var).grid(
            row=1, column=0, sticky="ew", pady=(0, 6)
        )

        self.event_list = tk.Listbox(panel, height=13, exportselection=False)
        self.event_list.grid(row=2, column=0, sticky="nsew")
        self.event_list.bind("<<ListboxSelect>>", self._on_select)
        panel.rowconfigure(2, weight=1)

        actions = ttk.Frame(panel)
        actions.grid(row=3, column=0, sticky="ew", pady=6)
        for column in range(2):
            actions.columnconfigure(column, weight=1)
        ttk.Button(actions, text="Mark squat start", command=self._mark_squat_start).grid(
            row=0, column=0, sticky="ew"
        )
        ttk.Button(actions, text="Mark squat bottom", command=self._mark_squat_bottom).grid(
            row=0, column=1, sticky="ew"
        )
        ttk.Button(actions, text="Complete squat", command=self._complete_squat).grid(
            row=1, column=0, sticky="ew"
        )
        ttk.Button(actions, text="Mark jump takeoff", command=self._mark_jump_takeoff).grid(
            row=1, column=1, sticky="ew"
        )
        ttk.Button(actions, text="Mark jump landing", command=self._complete_jump).grid(
            row=2, column=0, sticky="ew"
        )
        ttk.Button(actions, text="Delete selected", command=self._delete_selected).grid(
            row=2, column=1, sticky="ew"
        )
        ttk.Button(actions, text="Bicep curl start", command=lambda: self._begin_upper_body("bicep_curl")).grid(
            row=3, column=0, sticky="ew"
        )
        ttk.Button(actions, text="Bicep curl complete", command=lambda: self._complete_upper_body("bicep_curl")).grid(
            row=3, column=1, sticky="ew"
        )
        ttk.Button(actions, text="Shoulder press start", command=lambda: self._begin_upper_body("shoulder_press")).grid(
            row=4, column=0, sticky="ew"
        )
        ttk.Button(actions, text="Shoulder press complete", command=lambda: self._complete_upper_body("shoulder_press")).grid(
            row=4, column=1, sticky="ew"
        )

        edit = ttk.Frame(panel)
        edit.grid(row=4, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(edit, text="Edit selected field:").grid(row=0, column=0, sticky="w")
        self.field_var = tk.StringVar()
        self.field_menu = ttk.Combobox(
            edit, textvariable=self.field_var, state="readonly", width=18
        )
        self.field_menu.grid(row=0, column=1, sticky="ew")
        ttk.Button(
            edit,
            text="Set to current frame",
            command=self._update_selected_field,
        ).grid(row=1, column=0, columnspan=2, sticky="ew")
        edit.columnconfigure(1, weight=1)

        reviewer = ttk.Frame(panel)
        reviewer.grid(row=5, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(reviewer, text="Reviewer:").grid(row=0, column=0, sticky="w")
        self.reviewer_var = tk.StringVar(value=self.session.data.get("reviewer") or "")
        ttk.Entry(reviewer, textvariable=self.reviewer_var).grid(
            row=0, column=1, sticky="ew"
        )
        self.reviewed_var = tk.BooleanVar(
            value=bool(self.session.data.get("reviewed", False))
        )
        ttk.Checkbutton(
            reviewer,
            text="I reviewed the entire clip and labels",
            variable=self.reviewed_var,
        ).grid(row=1, column=0, columnspan=2, sticky="w")
        reviewer.columnconfigure(1, weight=1)
        ttk.Button(panel, text="Save annotations", command=self.save).grid(
            row=6, column=0, sticky="ew"
        )

        controls = ttk.Frame(main)
        controls.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Button(controls, text="Previous frame", command=self.previous_frame).grid(
            row=0, column=0
        )
        self.play_button = ttk.Button(controls, text="Play", command=self.toggle_play)
        self.play_button.grid(row=0, column=1)
        ttk.Button(controls, text="Next frame", command=self.next_frame).grid(
            row=0, column=2
        )
        self.frame_var = tk.StringVar(value="0")
        ttk.Entry(controls, textvariable=self.frame_var, width=8).grid(row=0, column=3)
        ttk.Button(controls, text="Go to frame", command=self._go_to_frame).grid(
            row=0, column=4
        )
        self.seek_scale = ttk.Scale(
            controls,
            from_=0,
            to=self.total_frames - 1,
            command=self._on_seek_scale,
        )
        self.seek_scale.grid(row=1, column=0, columnspan=5, sticky="ew", pady=(6, 0))
        controls.columnconfigure(4, weight=1)
        self.seek_scale.set(0)

    def seek_frame(self, frame_number: int) -> None:
        frame_number = max(0, min(self.total_frames - 1, frame_number))
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = self.capture.read()
        if not success:
            self.pause()
            return
        self.current_frame = frame_number
        height, width = frame.shape[:2]
        scale = min(960 / width, 640 / height, 1.0)
        if scale < 1:
            frame = cv2.resize(
                frame,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        encoded, png_buffer = cv2.imencode(".png", frame)
        if not encoded:
            raise RuntimeError("Could not encode the current video frame for display")
        self.photo = tk.PhotoImage(
            data=base64.b64encode(png_buffer.tobytes()).decode("ascii")
        )
        self.image_label.configure(image=self.photo)
        timestamp = frame_number / self.fps
        minutes, seconds = divmod(timestamp, 60)
        self.status_var.set(
            f"Frame {frame_number} / {self.total_frames - 1}  |  "
            f"{int(minutes):02d}:{seconds:05.2f}  |  {timestamp * 1000:.0f} ms"
        )
        self.frame_var.set(str(frame_number))
        self._syncing_seek = True
        self.seek_scale.set(frame_number)
        self._syncing_seek = False

    def _on_seek_scale(self, value: str) -> None:
        if hasattr(self, "capture") and not self.playing and not self._syncing_seek:
            self.seek_frame(round(float(value)))

    def _go_to_frame(self) -> None:
        try:
            frame = int(self.frame_var.get())
        except ValueError:
            messagebox.showerror("Invalid frame", "Enter a whole frame number.")
            return
        self.seek_frame(frame)

    def previous_frame(self) -> None:
        self.pause()
        self.seek_frame(self.current_frame - 1)

    def next_frame(self) -> None:
        self.pause()
        self.seek_frame(self.current_frame + 1)

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.playing = True
            self.play_button.configure(text="Pause")
            self._play_next()

    def pause(self) -> None:
        self.playing = False
        self.play_button.configure(text="Play")

    def _play_next(self) -> None:
        if not self.playing:
            return
        next_frame = self.current_frame + 1
        if next_frame >= self.total_frames:
            self.pause()
            return
        self.seek_frame(next_frame)
        self.root.after(max(1, round(1000 / self.fps)), self._play_next)

    def _run_action(self, action: Any) -> None:
        try:
            action()
        except ValueError as error:
            messagebox.showerror("Annotation not updated", str(error))
        self.refresh_events()

    def _mark_squat_start(self) -> None:
        self._run_action(lambda: self.session.begin_squat(self.current_frame))

    def _mark_squat_bottom(self) -> None:
        self._run_action(lambda: self.session.mark_squat_bottom(self.current_frame))

    def _complete_squat(self) -> None:
        self._run_action(lambda: self.session.complete_squat(self.current_frame))

    def _mark_jump_takeoff(self) -> None:
        self._run_action(lambda: self.session.begin_jump(self.current_frame))

    def _complete_jump(self) -> None:
        self._run_action(lambda: self.session.complete_jump(self.current_frame))

    def _begin_upper_body(self, exercise: str) -> None:
        self._run_action(
            lambda: self.session.begin_upper_body_rep(exercise, self.current_frame)
        )

    def _complete_upper_body(self, exercise: str) -> None:
        self._run_action(
            lambda: self.session.complete_upper_body_rep(exercise, self.current_frame)
        )

    def _selection(self) -> tuple[str, int, bool] | None:
        selection = self.event_list.curselection()
        return self._event_selection[selection[0]] if selection else None

    def _on_select(self, _: tk.Event[tk.Misc]) -> None:
        selected = self._selection()
        if selected is None:
            self.field_menu.configure(values=[])
            self.field_var.set("")
            return
        event_type = selected[0]
        fields = (
            ("start_frame", "bottom_frame", "end_frame")
            if event_type == "squat"
            else (
                ("takeoff_frame", "landing_frame")
                if event_type == "jump"
                else ("start_frame", "end_frame")
            )
        )
        self.field_menu.configure(values=fields)
        self.field_var.set(fields[0])

    def _update_selected_field(self) -> None:
        selected = self._selection()
        if selected is None:
            messagebox.showerror("Select an event", "Select an annotation to edit first.")
            return
        event_type, index, draft = selected
        field = self.field_var.get()
        if not field:
            messagebox.showerror("Select a field", "Choose which event frame to change.")
            return
        self._run_action(
            lambda: self.session.update_event(
                event_type,
                index,
                field,
                self.current_frame,
                draft=draft,
            )
        )

    def _delete_selected(self) -> None:
        selected = self._selection()
        if selected is None:
            return
        event_type, index, draft = selected
        self._run_action(
            lambda: self.session.remove_event(event_type, index, draft=draft)
        )

    def refresh_events(self) -> None:
        self.event_list.delete(0, tk.END)
        self._event_selection.clear()
        event_collections = (
            ("squat", self.session.data["squat_repetitions"]),
            ("jump", self.session.data["jump_repetitions"]),
            ("bicep_curl", self.session.data["bicep_curl_repetitions"]),
            ("shoulder_press", self.session.data["shoulder_press_repetitions"]),
        )
        for event_type, collection in event_collections:
            for index, event in enumerate(collection):
                if event_type == "squat":
                    label = (
                        f"Squat #{index + 1}: start {event['start_frame']}, "
                        f"bottom {event.get('bottom_frame', 'not marked')}, "
                        f"end {event['end_frame']}"
                    )
                elif event_type == "jump":
                    label = (
                        f"Jump #{index + 1}: takeoff {event['takeoff_frame']}, "
                        f"landing {event['landing_frame']}"
                    )
                else:
                    label = (
                        f"{event_type.replace('_', ' ').title()} #{index + 1}: "
                        f"start {event['start_frame']}, end {event['end_frame']}"
                    )
                self.event_list.insert(tk.END, label)
                self._event_selection.append((event_type, index, False))
        for index, draft in enumerate(self.session.drafts):
            if draft["type"] == "squat":
                bottom_frame = (
                    draft["bottom_frame"]
                    if draft["bottom_frame"] is not None
                    else "not marked"
                )
                label = (
                    f"Pending squat: start {draft['start_frame']}, "
                    f"bottom {bottom_frame}"
                )
            else:
                label = f"Pending jump: takeoff {draft['takeoff_frame']}"
            self.event_list.insert(tk.END, label)
            self._event_selection.append((draft["type"], index, True))

    def save(self) -> None:
        try:
            data = self.session.export(
                reviewer=self.reviewer_var.get(),
                reviewed=self.reviewed_var.get(),
            )
        except ValueError as error:
            messagebox.showerror("Cannot save annotations", str(error))
            return
        self.annotation_path.parent.mkdir(parents=True, exist_ok=True)
        self.annotation_path.write_text(
            json.dumps(data, indent=2) + "\n",
            encoding="utf-8",
        )
        messagebox.showinfo("Saved", f"Annotations saved to:\n{self.annotation_path}")

    def close(self) -> None:
        self.pause()
        self.capture.release()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    args = parser.parse_args()
    app = VideoAnnotationApp(args.video, args.annotations)
    app.root.mainloop()


if __name__ == "__main__":
    main()
