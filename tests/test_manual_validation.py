import tempfile
import unittest
from pathlib import Path

from ripple_rebuttal.manual_validation import manual_code, season


class ManualValidationTests(unittest.TestCase):
    def test_manual_catalog_parser_preserves_multiple_points(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manual.dat"
            path.write_text("309050524 267 187\n309050524 250 180\n")
            self.assertEqual(manual_code(path), [(309050524, 267.0, 187.0), (309050524, 250.0, 180.0)])

    def test_season_mapping(self):
        self.assertEqual(season(9), "autumn")
        self.assertEqual(season(1), "winter")


if __name__ == "__main__":
    unittest.main()
