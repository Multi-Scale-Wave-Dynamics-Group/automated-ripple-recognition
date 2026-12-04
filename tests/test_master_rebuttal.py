import json
import tempfile
import unittest
from pathlib import Path

from ripple_rebuttal.master import _ablation_effects, _effect_summary


class MasterRebuttalTests(unittest.TestCase):
    def test_paired_ablation_effects_and_interaction(self):
        rows=[]
        for repeat in range(3):
            for normalization,architecture,value in (("standard","vanilla",.5),("mad","vanilla",.6),("standard","secnn",.7),("mad","secnn",.9)):
                rows.append({"split_repeat":str(repeat),"normalization":normalization,"architecture":architecture,
                  "patch_f1":str(value),"patch_pr_auc":str(value),"patch_precision":str(value),"patch_recall":str(value),
                  "brier_score":str(1-value),"expected_calibration_error":str(1-value)})
        effects=_ablation_effects(rows)
        interaction=[row for row in effects if row["effect"]=="normalization_architecture_interaction"]
        self.assertEqual(len(interaction),3)
        self.assertAlmostEqual(interaction[0]["patch_f1"],.1)
        summary=_effect_summary(effects)
        self.assertEqual({row["paired_repeats"] for row in summary},{3})

    def test_master_result_nulls_are_json_null(self):
        value={"manual_events":None,"status":"NOT_READY_HUMAN_REVIEW"}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"master.json";path.write_text(json.dumps(value))
            loaded=json.loads(path.read_text())
        self.assertIsNone(loaded["manual_events"])


if __name__=="__main__":unittest.main()
