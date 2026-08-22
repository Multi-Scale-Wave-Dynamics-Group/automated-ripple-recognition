import csv
import unittest
from pathlib import Path

from ripple_rebuttal.splits import repeated_group_splits, validate_splits
from ripple_rebuttal.utils import RebuttalError

FIXTURE = Path(__file__).parent / "fixtures" / "patch_manifest.csv"
SEASONS = {"spring": [3,4,5], "summer": [6,7,8], "autumn": [9,10,11], "winter": [12,1,2]}


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with FIXTURE.open() as stream:
            cls.rows = list(csv.DictReader(stream))

    def test_repeated_split_is_deterministic_and_leak_free(self):
        left = repeated_group_splits(self.rows, SEASONS, repeats=3, seed=4)
        right = repeated_group_splits(self.rows, SEASONS, repeats=3, seed=4)
        self.assertEqual(left, right)
        summary = validate_splits(left)
        self.assertFalse(summary["errors"])
        for repeat in summary["repeats"].values():
            self.assertTrue(all(repeat[split]["nights"] > 0 for split in ("train", "validation", "test")))

    def test_event_unions_nights(self):
        rows = [dict(row) for row in self.rows]
        rows[2]["event_id"] = rows[0]["event_id"]
        split = repeated_group_splits(rows, SEASONS, repeats=1)
        event_splits = {row["split"] for row in split if row["event_id"] == rows[0]["event_id"]}
        self.assertEqual(len(event_splits), 1)

    def test_duplicate_hash_across_splits_rejected(self):
        split = repeated_group_splits(self.rows, SEASONS, repeats=1)
        first = split[0]
        other = next(row for row in split if row["split"] != first["split"])
        other["patch_hash"] = first["patch_hash"]
        with self.assertRaises(RebuttalError):
            validate_splits(split)

    def test_sixty_nights_follow_requested_proportions(self):
        rows = [{"image_or_patch_id": f"p{i}", "source_filename": f"f{i}",
                 "timestamp": f"2024-01-{i % 28 + 1:02d}T22:00:00",
                 "observing_night_id": f"night{i:02d}", "class_label": "ripple",
                 "patch_hash": f"hash{i}", "event_id": f"event{i}"}
                for i in range(60)]
        split = repeated_group_splits(rows, SEASONS, repeats=1, seed=4)
        counts = {name: len({row["observing_night_id"] for row in split if row["split"] == name})
                  for name in ("train", "validation", "test")}
        self.assertEqual(counts, {"train": 42, "validation": 9, "test": 9})


if __name__ == "__main__":
    unittest.main()
