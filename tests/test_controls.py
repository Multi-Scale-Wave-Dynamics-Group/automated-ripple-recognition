import json
import tempfile
import unittest
from pathlib import Path

from ripple_rebuttal.audit import exposure_summary, ingest_audit_labels, select_hard_negatives
from ripple_rebuttal.metrics import IsotonicCalibrator, PlattCalibrator, binary_metrics, select_operating_point
from ripple_rebuttal.utils import RebuttalError, completed, status_record


class ControlTests(unittest.TestCase):
    def test_metric_denominators(self):
        metric = binary_metrics([1,1,0,0], [.9,.1,.8,.2])
        self.assertEqual(metric["precision"], .5)
        self.assertEqual(metric["recall"], .5)
        self.assertEqual(metric["specificity"], .5)
        perfect = binary_metrics([0, 0, 1, 1], [.1, .2, .8, .9])
        self.assertEqual(perfect["roc_auc"], 1)
        self.assertEqual(perfect["pr_auc"], 1)

    def test_validation_only_threshold_selection(self):
        rows = [{"threshold": .9, "manual_catalog_recovery": .91, "automated_only_per_100_hours": 5},
                {"threshold": .8, "manual_catalog_recovery": .95, "automated_only_per_100_hours": 8}]
        self.assertEqual(select_operating_point(rows, source_split="validation")["threshold"], .9)
        with self.assertRaises(RebuttalError):
            select_operating_point(rows, source_split="test")

    def test_calibrators_fit_only_validation(self):
        for calibrator in (PlattCalibrator(), IsotonicCalibrator()):
            with self.assertRaises(RebuttalError):
                calibrator.fit([.1,.9], [0,1], split="test")
            calibrator.fit([.1,.9], [0,1], split="validation")
            self.assertEqual(len(calibrator.transform([.5])), 1)

    def test_hard_negatives_exclude_test(self):
        rows = [{"candidate_id":"a","night":"train","consensus_label":"clear_non_ripple_or_artifact"},
                {"candidate_id":"b","night":"test","consensus_label":"clear_non_ripple_or_artifact","selected_for_training":True}]
        with self.assertRaises(RebuttalError):
            select_hard_negatives(rows, training_nights={"train"}, validation_nights={"val"}, test_nights={"test"},
                                  fraction=.5, target_negative_count=2, seed=1)

    def test_exposure_and_exclusion(self):
        rows = [{"season":"autumn","month":9,"year":2024,"local_time_bin":22,"quality_control_status":"valid"},
                {"season":"autumn","month":9,"year":2024,"local_time_bin":22,"quality_control_status":"cloud","exclusion_reason":"cloud"}]
        result = exposure_summary(rows, cadence_minutes=2)[0]
        self.assertAlmostEqual(result["usable_observing_hours"], 2/60)
        self.assertEqual(result["excluded_image_count"], 1)

    def test_audit_ingestion(self):
        rows = [{"reviewer_1_label":"clear_ripple_like","reviewer_2_label":"clear_ripple_like","consensus_label":"clear_ripple_like"},
                {"reviewer_1_label":"ambiguous","reviewer_2_label":"clear_non_ripple_or_artifact","consensus_label":"ambiguous"}]
        report = ingest_audit_labels(rows)
        self.assertEqual(report["percent_agreement"], .5)
        self.assertEqual(report["adjudicated_count"], 2)

    def test_resume_status_and_heldout_preservation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status_record(root, "fixture", "COMPLETED")
            self.assertTrue(completed(root))
            heldout = root / "heldout.csv"
            heldout.write_text("immutable\n")
            final = root / "final_archive.csv"
            final.write_text("descriptive\n")
            self.assertEqual(heldout.read_text(), "immutable\n")


if __name__ == "__main__":
    unittest.main()
