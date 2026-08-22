from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ripple_candidate_audit import CANONICAL_ID, EXPECTED_CHECKPOINT_SHA256
from ripple_candidate_audit.core import (
    convert_archive_coordinate, manual_support, maximum_cardinality, roi_mask,
)
from ripple_candidate_audit.io import sha256, stable_id
from ripple_candidate_audit.selection import stratified_sample


ROOT = Path(__file__).resolve().parents[1]


class CanonicalConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(
            (ROOT / "configs/canonical_inference_r100clip_threshold095.json").read_text()
        )

    def test_configuration_id_and_checkpoint_hash(self):
        self.assertEqual(self.config["configuration_id"], CANONICAL_ID)
        checkpoint = ROOT / "previous_weight/best_model_RippleSEModel.pth"
        self.assertEqual(sha256(checkpoint), EXPECTED_CHECKPOINT_SHA256)
        self.assertEqual(self.config["model"]["checkpoint_sha256"], EXPECTED_CHECKPOINT_SHA256)

    def test_strict_operational_threshold(self):
        self.assertEqual(
            self.config["score_processing"]["decision_rule"],
            "interpolated_smoothed_score > 0.95",
        )
        values = np.array([0.95, np.nextafter(0.95, 1.0)])
        self.assertEqual((values > 0.95).tolist(), [False, True])

    def test_saved_canonical_accounting_identity(self):
        import csv
        source = ROOT / "outputs/manual_location_validation_20260722/radius100_threshold095_r100clip_object_validation"
        def count(name):
            with (source / name).open(newline="") as stream:
                return sum(1 for _ in csv.DictReader(stream))
        matched = count("one_to_one_true_positive_pairs.csv")
        models = count("model_object_outcomes.csv")
        with (source / "model_object_outcomes.csv").open(newline="") as stream:
            unmatched = sum(
                row["reference_outcome"] == "unadjudicated_fp_candidate"
                for row in csv.DictReader(stream)
            )
        self.assertEqual((matched, unmatched, models), (263, 408, 671))
        self.assertEqual(matched + unmatched, models)


class CoordinateAndMatchingTests(unittest.TestCase):
    def test_known_manual_coordinate_orientation(self):
        # First canonical annotation: source (267,187) -> display (239,159).
        self.assertEqual(convert_archive_coordinate(267, 187, 426), (239, 159))
        expected = (239, 159)
        reflected = (426 - expected[0], expected[1])
        swapped = expected[::-1]
        one_based_error = (expected[0] + 1, expected[1] + 1)
        double_rotation = (426 - expected[1], expected[0])
        for wrong in (reflected, swapped, one_based_error, double_rotation):
            self.assertNotEqual(wrong, expected)

    def test_explicit_resolution_conversion_applied_once(self):
        once = convert_archive_coordinate(534, 374, 426, source_to_display_scale=2)
        omitted = convert_archive_coordinate(534, 374, 426, source_to_display_scale=1)
        twice = convert_archive_coordinate(534, 374, 426, source_to_display_scale=4)
        self.assertEqual(once, (239, 159))
        self.assertNotEqual(omitted, once)
        self.assertNotEqual(twice, once)

    def test_manual_support_is_41_square_and_roi_eligible(self):
        support = manual_support(212.5, 203.5, (408, 426))
        self.assertEqual(int(support.sum()), 41 * 41)
        ys, xs = np.nonzero(support)
        self.assertEqual((xs.max() - xs.min() + 1, ys.max() - ys.min() + 1), (41, 41))
        self.assertFalse(np.any(support & ~roi_mask((408, 426))))

    def test_same_frame_maximum_cardinality_assignment(self):
        # Greedy maximum-overlap would choose (0,0) and lose the second edge.
        overlap = np.array([[10, 9], [8, 0]])
        pairs = maximum_cardinality(overlap)
        self.assertEqual(set(pairs), {(0, 1), (1, 0)})
        self.assertEqual(len(pairs), 2)


class BlindingAndSelectionTests(unittest.TestCase):
    def test_deterministic_blind_ids(self):
        self.assertEqual(stable_id("BM", 42, "C1"), stable_id("BM", 42, "C1"))
        self.assertNotEqual(stable_id("BM", 42, "C1"), stable_id("BM", 42, "C2"))

    def test_stratified_selection_is_deterministic_and_nonduplicated(self):
        seasons = ("spring", "summer", "autumn", "winter")
        rows = []
        groups = {}
        for index in range(48):
            candidate = f"C{index:03d}"
            rows.append({
                "candidate_id": candidate, "frame_id": f"F{index:03d}",
                "season": seasons[index % 4], "maximum_model_score": str(.951 + index / 10000),
                "clipped_area": str(100 + index), "distance_from_roi_center": str(index),
            })
            groups[candidate] = f"G{index:03d}"
        first = stratified_sample(rows, groups, 32, 42)
        second = stratified_sample(rows, groups, 32, 42)
        self.assertEqual([r["candidate_id"] for r in first], [r["candidate_id"] for r in second])
        self.assertEqual(len({r["frame_id"] for r in first}), len(first))
        self.assertEqual(len({groups[r["candidate_id"]] for r in first}), len(first))

    def test_generated_forms_have_no_automatic_labels_or_score_fields(self):
        from ripple_candidate_audit.review import make_forms
        from ripple_candidate_audit.io import read_csv, write_csv
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "review").mkdir()
            write_csv(root / "review/blind_key_private.csv",
                      [{"blind_id": "BM001", "candidate_id": "C1"}])
            make_forms(root, 42)
            row = read_csv(root / "review/reviewer_A_morphology.csv")[0]
            self.assertEqual(row["morphology_label"], "")
            self.assertFalse(any("score" in field or "season" in field or "candidate" in field
                                 for field in row))

    def test_interim_text_has_no_placeholders_or_operational_099(self):
        from ripple_candidate_audit.manuscript import write_interim
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_interim(root, {
                "eligible_model_components": 671, "matched_pairs": 263,
                "unmatched_components": 408,
            })
            paths = list((root / "manuscript").glob("*.txt")) + list((root / "rebuttal").glob("*.txt"))
            text = "\n".join(path.read_text() for path in paths)
            self.assertNotIn("{N_", text)
            self.assertNotIn("operational threshold 0.99", text.lower())
            self.assertNotIn("false positive", text.lower())

    def test_candidate_status_uses_component_not_event_terminology(self):
        output = ROOT / "outputs/reviewer1_unmatched_component_audit_20260729_v1/catalogs/unmatched_components.csv"
        if not output.is_file():
            self.skipTest("audit output not generated")
        import csv
        with output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 408)
        self.assertTrue(all(row["candidate_status"] == "unadjudicated_automated_candidate" for row in rows))
        self.assertTrue(all("event" not in row["candidate_status"] and
                            "false_positive" not in row["candidate_status"] for row in rows))


if __name__ == "__main__":
    unittest.main()
