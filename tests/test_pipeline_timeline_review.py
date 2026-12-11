import json
import tempfile
import unittest
from pathlib import Path

from unittest import mock

from run_pipeline import (
    build_timeline_editor_command,
    save_set_ranges,
    wait_for_review_control,
)


class PipelineTimelineReviewTests(unittest.TestCase):
    def test_valid_review_decision_survives_transient_cleanup_lock(self):
        control = mock.Mock()
        control.is_file.return_value = True
        control.read_text.return_value = "reviewed\n"
        control.unlink.side_effect = PermissionError("temporarily locked")

        with mock.patch("run_pipeline.time.sleep"):
            self.assertEqual(wait_for_review_control(control), "reviewed")

        self.assertEqual(control.unlink.call_count, 20)

    def test_set_ranges_are_persisted_for_the_editor(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "set_ranges.json"
            save_set_ranges(path, [[10.0, 20.0], [30.0, 45.0]])

            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                [
                    {"set": 1, "start": 10.0, "end": 20.0},
                    {"set": 2, "start": 30.0, "end": 45.0},
                ],
            )

    def test_resume_without_ranges_preserves_existing_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "set_ranges.json"
            path.write_text('[{"set": 1, "start": 5, "end": 50}]\n', encoding="utf-8")
            save_set_ranges(path, None)

            self.assertEqual(json.loads(path.read_text()), [{"set": 1, "start": 5, "end": 50}])

    def test_editor_command_uses_reviewed_rallies_and_set_ranges(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = root / "match.mp4"
            rallies = root / "rallies_with_hitl.json"
            ranges = root / "set_ranges.json"
            ranges.write_text("[]", encoding="utf-8")

            command = [str(value) for value in build_timeline_editor_command(video, rallies, ranges)]

            self.assertIn("rally_timeline_editor.py", command[2])
            self.assertEqual(command[command.index("--video") + 1], str(video))
            self.assertEqual(command[command.index("--rallies-json") + 1], str(rallies))
            self.assertEqual(command[command.index("--set-ranges-json") + 1], str(ranges))


if __name__ == "__main__":
    unittest.main()

