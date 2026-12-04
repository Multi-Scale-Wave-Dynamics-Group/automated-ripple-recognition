import csv
import tempfile
import unittest
from pathlib import Path

from ripple_rebuttal.cli import main

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
PIPELINE = ROOT / "configs" / "rebuttal" / "pipeline.yaml"
SPLIT = ROOT / "configs" / "rebuttal" / "split_config.yaml"


class SyntheticIntegrationTests(unittest.TestCase):
    def test_dependency_free_analysis_sequence_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "outputs"
            self.assertEqual(main(["create-splits", "--config", str(SPLIT), "--manifest", str(FIXTURES / "patch_manifest.csv"), "--output-root", str(output)]), 0)
            self.assertEqual(main(["build-events", "--config", str(PIPELINE), "--detections", str(FIXTURES / "detections.csv"), "--output-root", str(output)]), 0)
            automated = output / "event_catalogs" / "events.csv"
            self.assertTrue(automated.exists())
            self.assertEqual(main(["match-catalogs", "--config", str(PIPELINE), "--manual", str(FIXTURES / "manual_events.csv"),
                                   "--automated", str(automated), "--output-root", str(output)]), 0)
            self.assertEqual(main(["calculate-exposure", "--config", str(PIPELINE), "--images", str(FIXTURES / "image_qc.csv"),
                                   "--output-root", str(output)]), 0)
            predictions = Path(directory) / "predictions.csv"
            with predictions.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["split", "label", "score"])
                writer.writeheader()
                writer.writerows([{"split":"test","label":0,"score":.1},{"split":"test","label":1,"score":.9},
                                  {"split":"validation","label":0,"score":.2},{"split":"validation","label":1,"score":.8}])
            self.assertEqual(main(["calibration", "--config", str(PIPELINE), "--predictions", str(predictions), "--output-root", str(output)]), 0)
            self.assertEqual(main(["summarize", "--config", str(PIPELINE), "--output-root", str(output)]), 0)
            self.assertTrue((output / "tables" / "minimum_summary.csv").exists())
            # A completed identical stage is skipped rather than overwritten.
            self.assertEqual(main(["build-events", "--config", str(PIPELINE), "--detections", str(FIXTURES / "detections.csv"),
                                   "--output-root", str(output), "--resume"]), 0)

    def test_dry_run_ablation_records_twelve_matched_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self.assertEqual(main(["ablation-grid", "--config", str(PIPELINE), "--output-root", str(output), "--dry-run"]), 0)
            intended = next((output / "runs").glob("ablation-grid-*/intended_runs.json"))
            import json
            self.assertEqual(len(json.loads(intended.read_text())), 12)


if __name__ == "__main__":
    unittest.main()
