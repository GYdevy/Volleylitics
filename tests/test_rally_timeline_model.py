import unittest

from rally_timeline_model import RallyTimelineModel, TimelineValidationError


class RallyTimelineModelTests(unittest.TestCase):
    def setUp(self):
        self.model = RallyTimelineModel(
            [
                {"start": 10, "end": 20, "set": 1, "label": "CNN"},
                {"start": 30, "end": 40, "set": 1, "label": "HITL"},
                {"start": 110, "end": 120, "set": 2, "label": "CNN"},
            ],
            duration=200,
            set_ranges=[[0, 90], [100, 190]],
        )

    def test_add_update_delete_and_undo(self):
        editor_id = self.model.add(45, 50, 1)
        self.model.update(editor_id, end=55)
        self.assertEqual(self.model.get(editor_id)["end"], 55)
        self.model.delete(editor_id)
        with self.assertRaises(TimelineValidationError):
            self.model.get(editor_id)
        self.assertTrue(self.model.undo())
        self.assertEqual(self.model.get(editor_id)["end"], 55)

    def test_approve_and_delete_survive_round_trip(self):
        approved_id = self.model.rallies[0]["_editor_id"]
        deleted_id = self.model.rallies[1]["_editor_id"]
        self.model.approve(approved_id)
        self.model.delete(deleted_id)

        reopened = RallyTimelineModel(
            self.model.serializable(),
            duration=200,
            set_ranges=[[0, 90], [100, 190]],
        )

        self.assertEqual(len(reopened.rallies), 2)
        self.assertEqual(reopened.rallies[0]["label"], "APPROVED")
        self.assertEqual(reopened.rallies[0]["source_label"], "CNN")
        self.assertNotIn((30.0, 40.0), {
            (item["start"], item["end"]) for item in reopened.rallies
        })

    def test_split_can_leave_dead_time_between_rallies(self):
        editor_id = self.model.rallies[1]["_editor_id"]
        second_id = self.model.split(editor_id, 34, 36)

        first = self.model.get(editor_id)
        second = self.model.get(second_id)
        self.assertEqual((first["start"], first["end"]), (30, 34))
        self.assertEqual((second["start"], second["end"]), (36, 40))
        self.assertEqual(first["label"], "MANUAL_SPLIT")

    def test_rejects_overlaps_and_cross_set_edits(self):
        with self.assertRaises(TimelineValidationError):
            self.model.add(19, 25, 1)
        with self.assertRaises(TimelineValidationError):
            self.model.add(85, 105, 1)

    def test_serializable_removes_editor_and_clip_fields(self):
        self.model.rallies[0]["clip_path"] = "old.mp4"
        saved = self.model.serializable()

        self.assertNotIn("_editor_id", saved[0])
        self.assertNotIn("clip_path", saved[0])
        self.assertEqual(saved[0]["duration"], 10)


if __name__ == "__main__":
    unittest.main()
