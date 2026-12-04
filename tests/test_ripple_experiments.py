import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ripple_experiments.design import factorial_contrasts,run_grid,select_validation_threshold,validate_pairing
from ripple_experiments.models import build_model,non_se_signature
from ripple_experiments.preprocessing import (normalize_mad,normalize_standard,
    pair_adjacent_frames,select_standard_k,signed_time_difference)
from ripple_experiments.statistics import exact_mcnemar,paired_wilcoxon,reviewer_agreement,validate_responses
from ripple_experiments.training import validate_verified_manifest
from ripple_experiments.visibility import (crossover_schedule,render_packages,
    select_cases,validate_schedule,write_schedule_and_forms)
from ripple_rebuttal.splits import repeated_group_splits,validate_splits


class PreprocessingTests(unittest.TestCase):
    def test_timestamp_pairing_and_missing_gap(self):
        rows=[{"frame_id":"f0","timestamp":"2024-01-01T00:00:00","observing_night":"n"},{"frame_id":"f1","timestamp":"2024-01-01T00:02:00","observing_night":"n"},{"frame_id":"f2","timestamp":"2024-01-01T00:08:00","observing_night":"n"}]
        pairs=pair_adjacent_frames(rows,expected_delta_minutes=2,tolerance_seconds=1)
        self.assertTrue(pairs[0]["usable"]); self.assertFalse(pairs[1]["usable"])

    def test_signed_difference_invalid_pixels_and_shape(self):
        old=np.array([[1,np.nan],[3,4.]]); new=np.array([[4,2],[1,9.]])
        result,valid=signed_time_difference(old,new,np.array([[1,1],[0,1]],bool))
        self.assertEqual(result[0,0],3); self.assertEqual(result[1,1],5)
        self.assertTrue(np.isnan(result[0,1])); self.assertTrue(np.isnan(result[1,0])); self.assertEqual(valid.sum(),2)
        with self.assertRaises(ValueError): signed_time_difference(np.zeros((2,2)),np.zeros((3,2)))

    def test_mad_standard_zero_spread_finite_clipped_deterministic(self):
        constant=np.full((4,5),7.0)
        mad,meta=normalize_mad(constant,epsilon=1e-6); standard,smeta=normalize_standard(constant,k=8,epsilon=1e-6)
        self.assertTrue(np.isfinite(mad).all()); self.assertTrue(np.isfinite(standard).all()); self.assertTrue(np.all(mad==.5)); self.assertTrue(np.all(standard==.5))
        image=np.array([[-100.,0,100.]])
        one,_=normalize_mad(image); two,_=normalize_mad(image)
        np.testing.assert_array_equal(one,two); self.assertTrue(((one>=0)&(one<=1)).all()); self.assertEqual(one.shape,image.shape)

    def test_training_only_k_selection(self):
        frames=[np.arange(25,dtype=float).reshape(5,5),np.arange(25,dtype=float).reshape(5,5)**2]
        k,records=select_standard_k(frames,frame_splits=["train","train"])
        self.assertIn(k,{row["k"] for row in records})
        with self.assertRaises(ValueError): select_standard_k(frames,frame_splits=["train","validation"])


class ArchitectureAndDesignTests(unittest.TestCase):
    def test_only_se_modules_differ_and_shapes_match(self):
        import torch
        baseline,secnn=build_model(use_se=False),build_model(use_se=True)
        self.assertEqual(non_se_signature(baseline),non_se_signature(secnn))
        x=torch.zeros(2,1,41,41); self.assertEqual(tuple(baseline(x).shape),(2,2)); self.assertEqual(tuple(secnn(x).shape),(2,2))
        self.assertGreater(sum(p.numel() for p in secnn.parameters()),sum(p.numel() for p in baseline.parameters()))

    def test_deterministic_grid_pairing_and_contrasts(self):
        first=run_grid(repeats=3,seed=731); self.assertEqual(first,run_grid(repeats=3,seed=731)); validate_pairing(first)
        contrasts=factorial_contrasts({("standard","baseline"):1,("mad","baseline"):3,("standard","se_cnn"):2,("mad","se_cnn"):5})
        self.assertEqual(contrasts["interaction"],1)

    def test_validation_only_threshold(self):
        rows=[{"split":"validation","label":0,"model_score":.2},{"split":"validation","label":1,"model_score":.8}]
        threshold,_=select_validation_threshold(rows,[.1,.5,.9]); self.assertEqual(threshold,.5)
        with self.assertRaises(ValueError): select_validation_threshold([{**rows[0],"split":"test"}],[.5])

    def test_trainer_rejects_ambiguous_input_manifest(self):
        row={field:"x" for field in {"difference_patch_path","class_index","image_or_patch_id","observing_night_id","event_id","split","repeat_number","random_seed","mad_center","mad_spread","standard_center","standard_spread","input_representation"}}
        row["input_representation"]="archive_IMAGEDATA0_provenance_unverified_likely_difference"
        with self.assertRaises(ValueError): validate_verified_manifest([row],8)

    def test_night_event_hash_integrity(self):
        rows=[]
        for index in range(12): rows.append({"source_filename":f"f{index}","timestamp":f"2024-{index%4+1:02d}-01T20:00:00","class_label":"ripple" if index%2 else "none","event_id":f"e{index}","patch_hash":f"h{index}","observing_night_id":f"n{index}"})
        split=repeated_group_splits(rows,{"winter":[12,1,2],"spring":[3,4,5],"summer":[6,7,8],"autumn":[9,10,11]},repeats=2,seed=7)
        self.assertFalse(validate_splits(split)["errors"])


class VisibilityTests(unittest.TestCase):
    def _cases(self):
        return [{"case_id":f"case{i}","reference_class":"positive" if i<4 else "negative","image_availability":"available","selection_stratum":str(i%2),"crop_x":2,"crop_y":2} for i in range(8)]

    def test_selection_and_crossover_balance_opposites(self):
        selected=select_cases(self._cases(),positive_count=4,negative_count=4,seed=4)
        schedule=crossover_schedule(selected,seed=9); validate_schedule(schedule)
        self.assertEqual(len(schedule),32)
        self.assertTrue(all("mad" not in row["blind_id"].lower() and "standard" not in row["blind_id"].lower() for row in schedule))

    def test_forms_hide_private_metadata(self):
        cases=select_cases(self._cases(),positive_count=4,negative_count=4,seed=4); schedule=crossover_schedule(cases,seed=9)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); write_schedule_and_forms(schedule,root)
            with (root/"human_visibility/reviewer_A_session1_form.csv").open() as stream: form=next(csv.DictReader(stream))
            self.assertEqual(form["ripple_like_present"],""); self.assertNotIn("normalization_condition",form); self.assertNotIn("reference_class",form)

    def test_synthetic_package_generator_hides_model_metadata(self):
        cases=self._cases()[:2]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); paths=[]
            for index in range(5):
                path=root/f"d{index}.npy"; np.save(path,np.arange(25,dtype=float).reshape(5,5)+index); paths.append(str(path))
            for row in cases: row.update({"difference_frame_paths":json.dumps(paths),"context_frame_paths":json.dumps(paths)})
            schedule=crossover_schedule(cases,reviewers=("A",),seed=3); count=render_packages(cases,schedule,root,standard_k=8,crop_size=5)
            self.assertEqual(count,4)
            for path in (root/"human_visibility/reviewer_A").rglob("*.png"):
                self.assertNotIn("condition",path.name.lower()); self.assertNotIn("score",path.name.lower()); self.assertNotIn("case",path.name.lower())

    def test_review_validation_pairing_statistics_and_agreement(self):
        row={"blind_id":"B1","session_date":"2026-01-01","ripple_like_present":"yes","confidence":"3","band_visibility":"4","at_least_two_coherent_bands":"yes","temporal_coherence":"uncertain","artifact_suspected":"no"}
        validate_responses([row],{"B1"})
        with self.assertRaises(ValueError): validate_responses([row,row],{"B1"})
        result=exact_mcnemar([False,False,True,False],[True,True,True,False]); self.assertEqual(result["mad_only"],2); self.assertAlmostEqual(result["risk_difference"],.5)
        self.assertEqual(paired_wilcoxon([1,2,3],[2,3,4])["median_paired_difference"],1)
        self.assertEqual(reviewer_agreement(["yes","no"],["yes","no"])["cohens_kappa"],1)


if __name__=="__main__": unittest.main()
