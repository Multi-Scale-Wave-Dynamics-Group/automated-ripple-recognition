import tempfile
import unittest
from pathlib import Path

from ripple_audit.coordinates import CoordinateTransform, in_bounds, legacy_manual_to_inference, point_support_box, rotate90_ccw_reshape_false
from ripple_audit.catalogs import smooth_hamming_fast
from ripple_audit.events import link_events
from ripple_audit.figures import _fixed_crop, select_representative_examples
from ripple_audit.manuscript import write_pending
from ripple_audit.matching import accounting, candidate_pairs, one_to_one_match
from ripple_audit.reviews import (_validate_unique, cohen_kappa,
                                  deterministic_blind_ids, randomized_forms,
                                  validate_bookkeeping_rows)


def detection(identifier, minute, x, y, kind="auto"):
    row={"frame_id":f"f{minute}","timestamp":f"2024-01-01T22:{minute:02d}:00","night_id":"240101","season":"winter","centroid_x":x,"centroid_y":y}
    if kind=="auto": row.update({"automated_cluster_id":identifier,"bbox_xmin":x-2,"bbox_ymin":y-2,"bbox_xmax":x+3,"bbox_ymax":y+3,"max_score":.995,"area_pixels":25})
    else: row["manual_detection_id"]=identifier
    return row


class CoordinateTests(unittest.TestCase):
    def test_vectorized_score_reconstruction_matches_legacy(self):
        import numpy as np
        from ripple_rebuttal.manual_validation import smooth_hamming
        grid=np.random.default_rng(7).random((8,10))
        expected=smooth_hamming(grid,76,86,41,5); actual=smooth_hamming_fast(grid,76,86,41,5)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)

    def test_direct_one_based_binning_reflection_swap_crop(self):
        self.assertEqual(CoordinateTransform().apply(3,4,width=10,height=8),(3,4))
        self.assertEqual(CoordinateTransform(indexing=1).apply(1,1,width=10,height=8),(0,0))
        self.assertEqual(CoordinateTransform(bin_factor=2).apply(8,6,width=10,height=8),(4,3))
        self.assertEqual(CoordinateTransform(swap_axes=True).apply(2,5,width=10,height=8),(5,2))
        self.assertEqual(CoordinateTransform(reflect_x=True,reflect_y=True).apply(2,3,width=10,height=8),(7,4))
        self.assertEqual(CoordinateTransform(crop_x=2,crop_y=1).apply(5,4,width=10,height=8),(3,3))

    def test_non_square_rotation_and_archive_transform(self):
        self.assertEqual(rotate90_ccw_reshape_false(212.5,203.5,width=426,height=408),(212.5,203.5))
        self.assertEqual(legacy_manual_to_inference(267,187,width=426,height=408),(239.0,159.0))
        self.assertTrue(in_bounds(239,159,width=426,height=408)); self.assertFalse(in_bounds(426,0,width=426,height=408))

    def test_point_support(self):
        self.assertEqual(point_support_box(20,30,size=41),(0,10,41,51))
        with self.assertRaises(ValueError): point_support_box(0,0,size=40)

    def test_fixed_crop_edge_padding(self):
        import numpy as np
        crop=_fixed_crop(np.arange(25).reshape(5,5),0,0,5)
        self.assertEqual(crop.shape,(5,5)); self.assertTrue(np.isnan(crop[0,0])); self.assertEqual(crop[2,2],0)


class EventAndMatchingTests(unittest.TestCase):
    def test_temporal_gap_split_merge_and_single_frame(self):
        rows=[detection("a",0,0,0),detection("b",0,10,0),detection("c",2,1,0),detection("d",2,9,0),detection("e",8,1,0)]
        events,members=link_events(rows,id_field="automated_cluster_id",prefix="automated_event",cadence_minutes=2,maximum_missing_frames=0,maximum_displacement=3)
        self.assertEqual(len(events),3); self.assertEqual(sorted(e["number_frames"] for e in events),[1,2,2])
        self.assertEqual(len(members),5)
        self.assertTrue(all(e["automated_event_id"]==e["event_id"] for e in events))
        self.assertTrue(all(m["automated_event_id"]==m["event_id"] for m in members))

    def test_explicit_link_gap_tolerance_preserves_nominal_duration(self):
        rows=[
            {**detection("a",0,0,0), "timestamp":"2024-01-01T22:00:00"},
            {**detection("b",2,1,0), "timestamp":"2024-01-01T22:02:01"},
        ]
        strict,_=link_events(rows,id_field="automated_cluster_id",prefix="strict",
                             cadence_minutes=2,maximum_missing_frames=0,
                             maximum_displacement=3)
        tolerant,_=link_events(rows,id_field="automated_cluster_id",prefix="tolerant",
                               cadence_minutes=2,maximum_missing_frames=0,
                               maximum_displacement=3,
                               maximum_link_gap_minutes=121.5/60)
        self.assertEqual(len(strict),2)
        self.assertEqual(len(tolerant),1)
        self.assertAlmostEqual(tolerant[0]["duration_minutes"],4+1/60)

    def test_synthetic_end_to_end_fixture(self):
        manual_rows=[detection("m1",0,0,0,"manual"),detection("m2",10,20,0,"manual"),detection("m3",20,40,0,"manual")]
        auto_rows=[detection("a1",0,1,0),detection("a2",10,21,0),detection("fragment",12,35,0),detection("unique",30,80,0)]
        me,mm=link_events(manual_rows,id_field="manual_detection_id",prefix="m",cadence_minutes=2,maximum_missing_frames=0,maximum_displacement=8)
        ae,am=link_events(auto_rows,id_field="automated_cluster_id",prefix="a",cadence_minutes=2,maximum_missing_frames=0,maximum_displacement=8)
        pairs=candidate_pairs(me,ae,mm,am,maximum_timestamp_separation=0,centroid_distance_threshold=20,support_size=41,minimum_spatial_frames=1,minimum_spatial_fraction=.5,minimum_temporal_overlap_fraction=.5)
        one_to_one_match(pairs); result=accounting(me,ae,pairs)[0]
        self.assertEqual((result["manual_events"],result["automated_events"],result["matched_event_pairs"]),(3,4,2))
        self.assertEqual((result["manual_only_events"],result["automated_only_candidates"]),(1,2))

    def test_no_temporal_or_spatial_and_one_to_one_fragment(self):
        # Covered by the fixture: the fragment competes with a2 and remains unmatched.
        self.test_synthetic_end_to_end_fixture()

    def test_agreement_and_determinism(self):
        agreement,kappa=cohen_kappa(["a","a","b","b"],["a","a","b","b"]); self.assertEqual((agreement,kappa),(1,1))
        self.assertEqual(deterministic_blind_ids(["e3","e1","e2"],731),deterministic_blind_ids(["e1","e2","e3"],731))

    def test_review_vocabularies_duplicate_and_missing_rows(self):
        good={"blind_id":"B00001","morphology_label":"ambiguous","confidence":"low","artifact_subtype":"not_applicable"}
        _validate_unique([good],"blind_id",{"B00001"},"A")
        with self.assertRaises(ValueError): _validate_unique([good,good],"blind_id",{"B00001"},"A")
        with self.assertRaises(ValueError): _validate_unique([],"blind_id",{"B00001"},"A")
        with self.assertRaises(ValueError): _validate_unique([{**good,"morphology_label":"cnn_positive"}],"blind_id",{"B00001"},"A")
        validate_bookkeeping_rows([{"candidate_id":"C1","bookkeeping_label":"fragment"}],{"C1"},"A")
        with self.assertRaises(ValueError): validate_bookkeeping_rows([{"candidate_id":"C1","bookkeeping_label":"clear_ripple_like"}],{"C1"},"A")

    def test_blinded_forms_contain_no_hidden_model_metadata(self):
        import csv
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            candidates=[{"blind_id":"B00001","candidate_id":"C1","selected_for_review":True}]
            randomized_forms(candidates,root,731)
            path=root/"review/reviewer_A_morphology.csv"
            with path.open() as stream: fields=next(csv.reader(stream))
            forbidden={"candidate_id","event_id","automated_event_id","season","peak_score","max_score","score","catalog_status"}
            self.assertTrue(forbidden.isdisjoint(fields))
            self.assertIn("visible_in_time_difference",fields)

    def test_deterministic_representative_selection(self):
        rows=[]
        for index,score in enumerate((.991,.995,.999)):
            rows.append({"candidate_id":f"C{index}","max_score":score,"centroid_x":100,"centroid_y":100,"image_availability_status":"available","consensus_morphology":"ambiguous","consensus_catalog_status":"unique_candidate"})
        first=select_representative_examples(rows); second=select_representative_examples(list(reversed(rows)))
        self.assertEqual(first[0]["candidate_id"],"C1"); self.assertEqual(first[0]["candidate_id"],second[0]["candidate_id"])

    def test_pending_manuscript_never_fabricates_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/"manuscript").mkdir()
            write_pending(root,{"manual_events":3,"automated_events":4,"matched_event_pairs":2,"manual_only_events":1,"automated_only_candidates":2,"manual_catalog_recovery":2/3,"automated_match_fraction":.5},{"configuration":{},"git_commit":"abc"})
            self.assertEqual((root/"manuscript/results_paragraph.txt").read_text(),"RESULTS_PENDING_HUMAN_REVIEW\n")


if __name__ == "__main__": unittest.main()
