from __future__ import annotations

import unittest

from benchmarks.annotation_session import AnnotationSession


def new_session() -> AnnotationSession:
    return AnnotationSession.empty(
        video_file="test/video_4.mp4",
        source_fps=30.0,
        total_frames=100,
    )


class AnnotationSessionTests(unittest.TestCase):
    def test_empty_template_contains_no_predicted_labels(self) -> None:
        exported = new_session().export(reviewer="", reviewed=False)
        self.assertEqual(exported["squat_repetitions"], [])
        self.assertEqual(exported["jump_repetitions"], [])
        self.assertIs(exported["reviewed"], False)

    def test_completed_manual_events_export_expected_schema(self) -> None:
        session = new_session()
        session.begin_squat(10)
        session.mark_squat_bottom(20)
        session.complete_squat(30)
        session.begin_jump(40)
        session.complete_jump(50)

        exported = session.export(reviewer="", reviewed=False)
        self.assertEqual(
            exported["squat_repetitions"],
            [{"start_frame": 10, "end_frame": 30, "bottom_frame": 20}],
        )
        self.assertEqual(
            exported["jump_repetitions"],
            [{"takeoff_frame": 40, "landing_frame": 50}],
        )

    def test_incomplete_annotations_are_preserved_as_drafts_and_not_reviewable(self) -> None:
        session = new_session()
        session.begin_jump(12)
        exported = session.export(reviewer="", reviewed=False)
        self.assertEqual(
            exported["pending_annotations"],
            [{"type": "jump", "takeoff_frame": 12, "landing_frame": None}],
        )
        with self.assertRaisesRegex(ValueError, "pending"):
            session.export(reviewer="Reviewer", reviewed=True)

    def test_reviewed_export_requires_reviewer_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "reviewer name"):
            new_session().export(reviewer=" ", reviewed=True)

    def test_frames_must_be_in_range_and_chronological(self) -> None:
        session = new_session()
        with self.assertRaisesRegex(ValueError, "in \\[0, 99\\]"):
            session.begin_jump(100)
        session.begin_jump(30)
        with self.assertRaisesRegex(ValueError, "chronological"):
            session.complete_jump(29)

    def test_completed_annotation_can_be_edited_and_removed(self) -> None:
        session = new_session()
        session.begin_jump(10)
        session.complete_jump(20)
        session.update_event("jump", 0, "landing_frame", 25)
        self.assertEqual(session.data["jump_repetitions"][0]["landing_frame"], 25)
        session.remove_event("jump", 0)
        self.assertEqual(session.data["jump_repetitions"], [])

    def test_upper_body_repetitions_use_start_and_completion_frames(self) -> None:
        session = new_session()
        session.begin_upper_body_rep("bicep_curl", 15)
        session.complete_upper_body_rep("bicep_curl", 35)
        session.begin_upper_body_rep("shoulder_press", 40)
        session.complete_upper_body_rep("shoulder_press", 70)
        exported = session.export(reviewer="Reviewer", reviewed=True)
        self.assertEqual(
            exported["bicep_curl_repetitions"],
            [{"start_frame": 15, "end_frame": 35}],
        )
        self.assertEqual(
            exported["shoulder_press_repetitions"],
            [{"start_frame": 40, "end_frame": 70}],
        )


if __name__ == "__main__":
    unittest.main()
