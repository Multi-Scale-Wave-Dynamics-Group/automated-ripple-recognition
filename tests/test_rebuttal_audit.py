import tempfile
import unittest
from pathlib import Path

from rebuttal_audit.__main__ import (
    challenge_independence_errors,
    discover,
    unresolved_placeholders,
)
from rebuttal_audit.legacy_validation import (
    one_to_one_frame_matches,
    point_in_mask_containment,
    support_box_mask_overlap,
    summarize_containment,
    summarize_frame_matches,
)


class ReviewerAuditTests(unittest.TestCase):
    def test_submission_placeholder_detection(self):
        self.assertEqual(unresolved_placeholders("Final prose."), [])
        self.assertEqual(unresolved_placeholders("TODO: replace [RESULT]"), ["[RESULT]", "TODO"])

    def test_challenge_set_independence(self):
        valid={"challenge_patch_id":"c1","source_night":"test","consensus_label":"clear_non_ripple_or_artifact"}
        self.assertEqual(challenge_independence_errors([valid],{"train"},{"val"}),[])
        invalid={"challenge_patch_id":"c2","source_night":"train","consensus_label":"ambiguous"}
        errors=challenge_independence_errors([invalid],{"train"},{"val"},{"c2"})
        self.assertEqual(len(errors),3)

    def test_inventory_accepts_json_array_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            repo=Path(directory);(repo/"outputs").mkdir();(repo/"outputs"/"records.json").write_text("[]\n")
            rows,markers=discover(repo,repo/"audit")
            self.assertEqual(len(rows),1)
            self.assertEqual(markers,[])
            self.assertTrue((repo/"audit"/"existing_output_inventory.csv").exists())

    def test_legacy_frame_matching_uses_common_unit_and_one_to_one(self):
        manual=[
            {"frame_id":"f1","manual_detection_id":"m1","centroid_x":10,"centroid_y":10,"season":"autumn","timestamp":"2003-09-01T01:00:00"},
            {"frame_id":"f1","manual_detection_id":"m2","centroid_x":13,"centroid_y":10,"season":"autumn","timestamp":"2003-09-01T01:00:00"},
        ]
        automated=[{"frame_id":"f1","automated_detection_id":"a1","centroid_x":11,"centroid_y":10,"season":"autumn","timestamp":"2003-09-01T01:00:00"}]
        rows=one_to_one_frame_matches(manual,automated,20)
        self.assertEqual(sum(row["status"]=="matched" for row in rows),1)
        self.assertEqual(sum(row["status"]=="manual_only" for row in rows),1)
        summary=summarize_frame_matches(rows,.99,1)[-1]
        self.assertEqual(summary["manual_points"],2)
        self.assertEqual(summary["automated_regions"],1)
        self.assertEqual(summary["manual_point_recovery"],.5)

    def test_contour_containment_allows_multiple_manual_points_per_region(self):
        import json
        manual=[
            {"frame_id":"f1","manual_detection_id":"m1","centroid_x":1,"centroid_y":1,"season":"autumn","timestamp":"2003-09-01T01:00:00"},
            {"frame_id":"f1","manual_detection_id":"m2","centroid_x":2,"centroid_y":1,"season":"autumn","timestamp":"2003-09-01T01:00:00"},
            {"frame_id":"f1","manual_detection_id":"m3","centroid_x":0,"centroid_y":0,"season":"autumn","timestamp":"2003-09-01T01:00:00"},
        ]
        automated=[{"frame_id":"f1","automated_detection_id":"a1","centroid_x":1.5,"centroid_y":1,
                    "season":"autumn","timestamp":"2003-09-01T01:00:00",
                    "mask_rle":json.dumps({"shape":[4,4],"runs":[[5,2]]})}]
        rows=point_in_mask_containment(manual,automated)
        self.assertEqual(sum(row["status"]=="contained_match" for row in rows),2)
        summary=summarize_containment(rows,1)[-1]
        self.assertEqual(summary["manual_points_inside_contour"],2)
        self.assertEqual(summary["automated_regions_containing_manual_point"],1)
        self.assertAlmostEqual(summary["manual_point_recovery"],2/3)
        self.assertEqual(summary["automated_region_match_fraction"],1.0)

    def test_manual_support_box_intersects_contour_without_center_containment(self):
        import json
        manual=[{"frame_id":"f1","manual_detection_id":"m1","centroid_x":5,"centroid_y":5,
                 "season":"autumn","timestamp":"2003-09-01T01:00:00"}]
        automated=[{"frame_id":"f1","automated_detection_id":"a1","centroid_x":7,"centroid_y":5,
                    "season":"autumn","timestamp":"2003-09-01T01:00:00",
                    "mask_rle":json.dumps({"shape":[12,12],"runs":[[67,1]]})}]
        strict=point_in_mask_containment(manual,automated)
        overlap=support_box_mask_overlap(manual,automated,2)
        self.assertFalse(any(row["status"]=="contained_match" for row in strict))
        self.assertTrue(any(row["status"]=="support_overlap_match" for row in overlap))


if __name__ == "__main__":
    unittest.main()
