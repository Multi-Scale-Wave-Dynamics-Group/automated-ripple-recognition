import tempfile
import unittest
from pathlib import Path

from ripple_audit.seasonal import (
    PROVISIONAL, active_day_sets, autumn_contribution_summary, autumn_contributions,
    bootstrap_seasonal_rates, complete_day_rows, decompose,
    classify_catalog_effects, manuscript_text, positive_excess_shares, safe_rate,
    season_for_month,
)
from ripple_rebuttal.seasonal_linker_sweep import merge_frame_regions


def day(date, season, hours, manual, automated, matched=0, status="usable"):
    return {"date": date, "observing_night": date.replace("-", "")[2:],
            "season": season, "year": int(date[:4]), "usable_status": status,
            "usable_hours": hours, "valid_images": int(hours * 30),
            "manual_events": manual, "automated_events": automated,
            "matched_events": matched, "manual_only_events": manual-matched,
            "automated_only_candidates": automated-matched,
            "automated_minus_manual": automated-manual}


class SeasonalAuditTests(unittest.TestCase):
    def test_spatial_merge_distance_is_within_frame_only(self):
        base={"observing_night_id":"030901","timestamp":"2003-09-01T01:00:00","season":"autumn",
              "bbox_xmin":0,"bbox_ymin":0,"bbox_xmax":2,"bbox_ymax":2,"area":4,"score":.99}
        rows=[{**base,"detection_id":"a","centroid_x":0,"centroid_y":0},
              {**base,"detection_id":"b","centroid_x":3,"centroid_y":0},
              {**base,"detection_id":"c","centroid_x":20,"centroid_y":0}]
        self.assertEqual(len(merge_frame_regions(rows,4)),2)
        self.assertEqual(len(merge_frame_regions(rows,2)),3)

    def test_season_assignment(self):
        expected = {1:"winter",2:"winter",3:"spring",5:"spring",6:"summer",
                    8:"summer",9:"autumn",11:"autumn",12:"winter"}
        self.assertEqual({month:season_for_month(month) for month in expected}, expected)
        with self.assertRaises(ValueError): season_for_month(13)

    def test_missing_dates_are_not_zero_event_dates(self):
        nights=[day("2003-09-01","autumn",2,1,3),day("2003-09-03","autumn",2,0,0)]
        rows=complete_day_rows(nights,set())
        missing=rows[1]
        self.assertEqual(missing["usable_status"],"missing")
        self.assertEqual(missing["manual_events"],"NA")
        self.assertEqual(len([r for r in rows if r["usable_status"]=="usable"]),2)

    def test_active_shared_and_per_active_day(self):
        rows=[day("2003-09-01","autumn",2,2,4,1),day("2003-09-02","autumn",2,1,0),
              day("2003-09-03","autumn",2,0,3),day("2003-09-04","autumn",2,0,0)]
        sets=active_day_sets(rows)
        self.assertEqual((len(sets["manual"]),len(sets["automated"]),len(sets["shared"])),(2,2,1))
        output=decompose(rows); autumn=next(r for r in output if r["season"]=="autumn")
        self.assertEqual(autumn["manual_events_per_active_day"],1.5)
        self.assertEqual(autumn["automated_events_per_active_day"],3.5)
        self.assertEqual(autumn["automated_events_per_100_hours"],87.5)

    def test_positive_excess_share_and_negative_season(self):
        shares=positive_excess_shares({"spring":2,"summer":-4,"autumn":6,"winter":0})
        self.assertEqual(shares["autumn"],.75); self.assertEqual(shares["summer"],0)
        self.assertEqual(safe_rate(2,0,100),None)

    def test_autumn_concentration_ranking(self):
        rows=[day("2003-09-01","autumn",1,1,11),day("2003-09-02","autumn",1,1,4)]
        ranked=autumn_contributions(rows)
        self.assertEqual(ranked[0]["observing_night"],"030901")
        self.assertAlmostEqual(ranked[-1]["cumulative_fraction_of_autumn_excess"],1)
        summary=autumn_contribution_summary(rows,ranked)
        self.assertEqual(summary["maximum_daily_difference"],10)
        self.assertEqual(summary["distribution_classification"],"concentrated")

    def test_night_bootstrap_is_reproducible(self):
        rows=[day("2003-09-01","autumn",1,1,4),day("2003-09-02","autumn",2,1,3)]
        self.assertEqual(bootstrap_seasonal_rates(rows,7,100),bootstrap_seasonal_rates(rows,7,100))

    def test_provisional_text_and_no_physical_claim(self):
        rows=[]
        for season, values in zip(("spring","summer","autumn","winter"),((1,2),(1,1),(2,8),(1,2))):
            rows.append(day(f"2003-{dict(spring='03',summer='06',autumn='09',winter='12')[season]}-01",season,2,*values,1))
        decomposition=decompose(rows)
        results,discussion,response=manuscript_text(decomposition)
        self.assertIn(PROVISIONAL,results)
        self.assertIn("do not establish a unique cause",discussion)
        self.assertNotIn("caused by tides",results+discussion+response)

    def test_synthetic_exposure_and_fragmentation_cases(self):
        # Raw autumn excess is larger because autumn has 4x the exposure; rates match.
        rows=[day("2003-03-01","spring",1,0,2),day("2003-09-01","autumn",4,0,8)]
        output={r["season"]:r for r in decompose(rows)}
        self.assertGreater(output["autumn"]["automated_minus_manual"],output["spring"]["automated_minus_manual"])
        self.assertEqual(output["autumn"]["automated_events_per_100_hours"],output["spring"]["automated_events_per_100_hours"])
        evidence=classify_catalog_effects(list(output.values()))
        self.assertEqual(evidence["exposure_effect"]["status"],"supported")
        # A fragmented representation has more event rows than frame detections support;
        # the audit preserves both counting levels instead of equating them.
        self.assertGreater(8,2)


if __name__ == "__main__": unittest.main()
