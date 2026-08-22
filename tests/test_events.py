import unittest

from ripple_rebuttal.events import (
    associate_temporally, event_catalog, match_catalogs, spatial_clusters,
)


def detection(identifier, minute, x, y):
    return {"detection_id": identifier, "timestamp": f"2024-01-01T22:{minute:02d}:00", "centroid_x": x, "centroid_y": y,
            "bbox_xmin": x-1, "bbox_ymin": y-1, "bbox_xmax": x+1, "bbox_ymax": y+1, "score": .9}


def event(identifier, start, end, x, y):
    return {"event_id": identifier, "start_time": start, "end_time": end, "centroid_x": x, "centroid_y": y,
            "bbox_xmin": x-1, "bbox_ymin": y-1, "bbox_xmax": x+1, "bbox_ymax": y+1}


class EventTests(unittest.TestCase):
    def test_spatial_clustering(self):
        clusters = spatial_clusters([[1,1,0],[0,0,0],[0,0,1]], minimum_size=1)
        self.assertEqual(sorted(cluster["area"] for cluster in clusters), [1,2])

    def test_temporal_association_fragmentation_and_gap(self):
        linked = associate_temporally([detection("a",0,5,5), detection("b",2,6,5), detection("c",8,7,5)],
                                      cadence_minutes=2, allowed_missing_frames=0, centroid_distance_pixels=3)
        self.assertEqual(len({row["event_id"] for row in linked}), 2)
        linked_gap = associate_temporally([detection("a",0,5,5), detection("b",4,6,5)],
                                          cadence_minutes=2, allowed_missing_frames=1, centroid_distance_pixels=3)
        self.assertEqual(len({row["event_id"] for row in linked_gap}), 1)

    def test_four_frame_interval_allowance(self):
        rows = [detection("a", 0, 5, 5), detection("b", 8, 6, 5)]
        strict = associate_temporally(
            rows, cadence_minutes=2, allowed_missing_frames=2,
            centroid_distance_pixels=3)
        relaxed = associate_temporally(
            rows, cadence_minutes=2, allowed_missing_frames=3,
            centroid_distance_pixels=3)
        self.assertEqual(len({row["event_id"] for row in strict}), 2)
        self.assertEqual(len({row["event_id"] for row in relaxed}), 1)

    def test_speed_scaled_centroid_gate(self):
        rows = [detection("a", 0, 5, 5), detection("b", 4, 24, 5)]
        linked = associate_temporally(
            rows, cadence_minutes=2, allowed_missing_frames=1,
            centroid_speed_pixels_per_minute=5)
        self.assertEqual(len({row["event_id"] for row in linked}), 1)
        rows[1]["centroid_x"] = 26
        linked = associate_temporally(
            rows, cadence_minutes=2, allowed_missing_frames=1,
            centroid_speed_pixels_per_minute=5)
        self.assertEqual(len({row["event_id"] for row in linked}), 2)

    def test_event_merging_prevention(self):
        rows = [detection("a",0,0,0), detection("b",0,10,0), detection("c",2,1,0), detection("d",2,9,0)]
        linked = associate_temporally(rows, cadence_minutes=2, allowed_missing_frames=0, centroid_distance_pixels=3)
        self.assertEqual(len({row["event_id"] for row in linked}), 2)

    def test_lifetime_inclusive(self):
        linked = associate_temporally([detection("a",0,5,5), detection("b",2,5,5)], cadence_minutes=2,
                                      allowed_missing_frames=0, centroid_distance_pixels=2)
        self.assertEqual(event_catalog(linked, cadence_minutes=2)[0]["duration_minutes"], 4)

    def test_simple_no_match_and_ambiguous_assignment(self):
        manual = [event("m0","2024-01-01T22:00:00","2024-01-01T22:02:00",0,0),
                  event("m1","2024-01-01T22:00:00","2024-01-01T22:02:00",10,0)]
        auto = [event("a0","2024-01-01T22:00:00","2024-01-01T22:02:00",1,0),
                event("a1","2024-01-01T22:00:00","2024-01-01T22:02:00",9,0),
                event("a2","2024-01-01T23:00:00","2024-01-01T23:02:00",0,0)]
        rows = match_catalogs(manual, auto, maximum_temporal_gap_minutes=0, maximum_centroid_distance=5,
                              minimum_iou=None, minimum_overlapping_frames=1)
        accepted = [row for row in rows if row["matched"]]
        self.assertEqual({(row["manual_event_id"], row["automated_event_id"]) for row in accepted}, {("m0","a0"),("m1","a1")})
        self.assertTrue(any("temporal_gap_exceeds_limit" in row["rejection_reason"] for row in rows))

    def test_fragmentation_and_merging_are_one_to_one(self):
        manual = [event("m","2024-01-01T22:00:00","2024-01-01T22:04:00",0,0)]
        auto = [event("a0","2024-01-01T22:00:00","2024-01-01T22:02:00",0,0),
                event("a1","2024-01-01T22:02:00","2024-01-01T22:04:00",0,0)]
        rows = match_catalogs(manual, auto, maximum_temporal_gap_minutes=0, maximum_centroid_distance=5,
                              minimum_iou=None, minimum_overlapping_frames=1)
        self.assertEqual(sum(row["matched"] for row in rows), 1)
        self.assertTrue(any(row["rejection_reason"] == "one_to_one_assignment_conflict" for row in rows))

    def test_sparse_archive_matching_records_unmatched_events(self):
        manual = [event("m0", "2024-01-01T22:00:00", "2024-01-01T22:02:00", 0, 0)]
        auto = [event("a0", "2024-01-01T22:00:00", "2024-01-01T22:02:00", 1, 0),
                event("a1", "2024-02-01T22:00:00", "2024-02-01T22:02:00", 1, 0)]
        rows = match_catalogs(manual, auto, maximum_temporal_gap_minutes=0, maximum_centroid_distance=5,
                              minimum_iou=None, minimum_overlapping_frames=1,
                              include_all_rejected=False)
        self.assertEqual(sum(row["matched"] for row in rows), 1)
        self.assertTrue(any(row["automated_event_id"] == "a1" and
                            row["rejection_reason"] == "no_temporal_candidate" for row in rows))

    def test_crossing_tracks_deterministic(self):
        rows = [detection("a",0,0,0), detection("b",0,10,0), detection("c",2,4,0), detection("d",2,6,0)]
        left = associate_temporally(rows, cadence_minutes=2, allowed_missing_frames=0, centroid_distance_pixels=7)
        right = associate_temporally(rows, cadence_minutes=2, allowed_missing_frames=0, centroid_distance_pixels=7)
        self.assertEqual(left, right)


if __name__ == "__main__":
    unittest.main()
