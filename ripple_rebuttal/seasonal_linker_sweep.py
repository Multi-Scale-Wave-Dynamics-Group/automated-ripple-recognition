"""Season-stratified validation sensitivity using cached threshold detections.

This separates within-frame spatial merging from temporal continuation: regions
within one image are merged at 4/8/12 pixels, then events are linked with a
fixed 8-pixel temporal centroid gate and 0/1/2/3 missing-frame allowances.
Each temporal-gap allowance is applied identically to manual and automated
detections.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from .events import associate_temporally, event_catalog, event_metrics, match_catalogs
from .utils import write_csv


def merge_frame_regions(rows: list[dict[str,Any]], distance: float) -> list[dict[str,Any]]:
    grouped: dict[tuple[str,str],list[dict[str,Any]]]=defaultdict(list)
    for row in rows: grouped[(row["observing_night_id"],row["timestamp"])].append(row)
    output=[]
    for (_,timestamp),items in sorted(grouped.items()):
        parent=list(range(len(items)))
        def find(i):
            while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
            return i
        def union(i,j):
            a,b=find(i),find(j)
            if a!=b: parent[b]=a
        for i,left in enumerate(items):
            for j in range(i+1,len(items)):
                right=items[j]
                if math.hypot(float(left["centroid_x"])-float(right["centroid_x"]),float(left["centroid_y"])-float(right["centroid_y"]))<=distance:
                    union(i,j)
        components: dict[int,list[dict[str,Any]]]=defaultdict(list)
        for i,row in enumerate(items): components[find(i)].append(row)
        for index,members in enumerate(components.values()):
            weights=[max(float(row.get("area",row.get("area_pixels",1))),1) for row in members]; total=sum(weights)
            base=dict(members[0]); base.update({
              "detection_id":f"{base['observing_night_id']}_{timestamp}_{distance:g}_{index}",
              "centroid_x":sum(float(row["centroid_x"])*w for row,w in zip(members,weights))/total,
              "centroid_y":sum(float(row["centroid_y"])*w for row,w in zip(members,weights))/total,
              "bbox_xmin":min(float(row["bbox_xmin"]) for row in members),"bbox_ymin":min(float(row["bbox_ymin"]) for row in members),
              "bbox_xmax":max(float(row["bbox_xmax"]) for row in members),"bbox_ymax":max(float(row["bbox_ymax"]) for row in members),
              "area":sum(weights),"score":max(float(row["score"]) for row in members),"merged_region_count":len(members)})
            output.append(base)
    return output


def run(
    sweep_root: Path,
    prepared: Path,
    output: Path,
    *,
    roi_radius: float | None = None,
    roi_center_x: float = 212.5,
    roi_center_y: float = 203.5,
    centroid_speed_pixels_per_minute: float | None = None,
) -> None:
    thresholds=(.90,.95,.97,.99); merge_distances=(4.,8.,12.); gaps=(0,1,2,3); seasons=("spring","summer","autumn","winter")
    experiment_root=sweep_root.parents[2]
    selected_path=experiment_root/"deployment_validation"/sweep_root.parent.name/sweep_root.name/"inference/selected_nights.csv"
    with selected_path.open(newline="") as stream:
        nights={row["observing_night_id"] for row in csv.DictReader(stream)}
    with (prepared/"manual_detections.csv").open(newline="") as stream:
        manual=[row for row in csv.DictReader(stream) if row["observing_night_id"] in nights]
    if roi_radius is not None:
        manual=[
            row for row in manual
            if math.hypot(float(row["centroid_x"])-roi_center_x,
                          float(row["centroid_y"])-roi_center_y) <= roi_radius
        ]
    rows=[]
    for threshold in thresholds:
        path=sweep_root/f"detections_threshold_{threshold:.2f}.csv"
        if not path.exists(): raise FileNotFoundError(f"threshold detections unavailable: {path}")
        with path.open(newline="") as stream: detections=list(csv.DictReader(stream))
        if roi_radius is not None:
            detections=[
                row for row in detections
                if math.hypot(float(row["centroid_x"])-roi_center_x,
                              float(row["centroid_y"])-roi_center_y) <= roi_radius
            ]
        for merge_distance in merge_distances:
            merged=merge_frame_regions(detections,merge_distance)
            for missing in gaps:
                for season in seasons:
                    manual_season=[row for row in manual if row["season"]==season]
                    auto_season=[row for row in merged if row["season"]==season]
                    link_options = (
                        {"centroid_speed_pixels_per_minute": centroid_speed_pixels_per_minute}
                        if centroid_speed_pixels_per_minute is not None
                        else {"centroid_distance_pixels": 8}
                    )
                    manual_linked=associate_temporally([{**row,"detection_id":row["manual_detection_id"]} for row in manual_season],cadence_minutes=2,allowed_missing_frames=missing,**link_options)
                    auto_linked=associate_temporally(auto_season,cadence_minutes=2,allowed_missing_frames=missing,**link_options)
                    me,ae=event_catalog(manual_linked,cadence_minutes=2),event_catalog(auto_linked,cadence_minutes=2)
                    pairs=match_catalogs(me,ae,maximum_temporal_gap_minutes=0,maximum_centroid_distance=20,minimum_iou=None,minimum_overlapping_frames=1,cadence_minutes=2,include_all_rejected=False)
                    metrics=event_metrics(pairs,len(me),len(ae))
                    # Exposure comes from all selected image rows, not annotations.
                    with (prepared/"image_manifest.csv").open(newline="") as stream:
                        image_count=sum(row["observing_night_id"] in nights and row["season"]==season for row in csv.DictReader(stream))
                    hours=image_count*2/60
                    candidate_pairs=[row for row in pairs if row["candidate"]]
                    manual_candidates: dict[str,set[str]]=defaultdict(set); auto_candidates: dict[str,set[str]]=defaultdict(set)
                    for pair in candidate_pairs:
                        manual_candidates[pair["manual_event_id"]].add(pair["automated_event_id"]); auto_candidates[pair["automated_event_id"]].add(pair["manual_event_id"])
                    rows.append({"source_split":"validation","season":season,"score_threshold":threshold,
                      "spatial_merge_distance_pixels":merge_distance,
                      "temporal_centroid_gate_pixels":8 if centroid_speed_pixels_per_minute is None else "",
                      "temporal_centroid_speed_pixels_per_minute":centroid_speed_pixels_per_minute,
                      "roi_radius_pixels":roi_radius,
                      "roi_center_x":roi_center_x,"roi_center_y":roi_center_y,
                      "allowed_missing_frames":missing,**metrics,"usable_observing_hours":hours,
                      "automated_only_per_100_hours":100*metrics["automated_only_candidates"]/hours if hours else None,
                      "fragmentation_rate":sum(len(v)>1 for v in manual_candidates.values())/len(me) if me else None,
                      "merge_rate":sum(len(v)>1 for v in auto_candidates.values())/len(ae) if ae else None,
                      "status":"COMPLETED_VALIDATION_ONLY"})
    output.mkdir(parents=True,exist_ok=True); write_csv(output/"seasonal_sweep.csv",rows)


def main()->int:
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--sweep-root",type=Path,required=True); p.add_argument("--prepared",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--roi-radius",type=float); p.add_argument("--roi-center-x",type=float,default=212.5); p.add_argument("--roi-center-y",type=float,default=203.5)
    p.add_argument("--centroid-speed-pixels-per-minute",type=float)
    a=p.parse_args(); run(a.sweep_root.resolve(),a.prepared.resolve(),a.output.resolve(),
                          roi_radius=a.roi_radius,roi_center_x=a.roi_center_x,
                          roi_center_y=a.roi_center_y,
                          centroid_speed_pixels_per_minute=a.centroid_speed_pixels_per_minute); return 0

if __name__=="__main__": raise SystemExit(main())
