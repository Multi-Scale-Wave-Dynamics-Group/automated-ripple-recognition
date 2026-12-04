"""Automated-only manifest construction and deterministic audit sampling."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import math
from pathlib import Path
import random
from typing import Any

from .reviews import deterministic_blind_ids
from .utils import stable_id


def _dt(value: Any) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def build_candidate_manifest(manual_events: list[dict[str,Any]], automated_events: list[dict[str,Any]], pairs: list[dict[str,Any]],
                             image_manifest: list[dict[str,Any]], *, seed: int,
                             maximum_review: int | None = None,
                             review_all: bool = False) -> list[dict[str,Any]]:
    import pandas as pd

    matched={row["automated_event_id"] for row in pairs if row["final_match"]}; available={row["frame_id"] for row in image_manifest}
    candidates=[dict(row) for row in automated_events if row["event_id"] not in matched]
    blind=deterministic_blind_ids([row["event_id"] for row in candidates],seed)
    for row in candidates:
        nearest=None; best=(math.inf,math.inf)
        for manual in manual_events:
            time_gap=max(0.0,(_dt(manual["start_time"])-_dt(row["end_time"])).total_seconds()/60,(_dt(row["start_time"])-_dt(manual["end_time"])).total_seconds()/60)
            distance=math.hypot(float(row["centroid_x"])-float(manual["centroid_x"]),float(row["centroid_y"])-float(manual["centroid_y"]))
            if (time_gap,distance)<best: best=(time_gap,distance); nearest=manual
        row.update({
            "candidate_id":stable_id("candidate",row["event_id"]),"blind_id":blind[row["event_id"]],"automated_event_id":row["event_id"],
            "night_id":row["observing_night"],"max_score":row["peak_score"],"distance_from_image_center":math.hypot(float(row["centroid_x"])-212.5,float(row["centroid_y"])-203.5),
            "nearest_manual_event_id":nearest["event_id"] if nearest else "",
            "nearest_manual_distance":best[1] if nearest else "",
            "nearest_manual_spatial_distance":best[1] if nearest else "",
            "nearest_manual_time_difference":best[0] if nearest else "",
            "possible_duplicate_event_id":"","possible_fragment_event_id":"",
            "suspected_duplicate_event_id":"","suspected_split_event_id":"",
            "image_availability_status":"available" if row["peak_frame_id"] in available else "missing_peak_frame",
            "audit_package_path":"","selected_for_review":False,"inclusion_probability":0.0,
        })
    # Non-morphological bookkeeping hints are based only on track proximity and
    # remain hidden from first-pass reviewers.
    by_night: dict[str,list[dict[str,Any]]]=defaultdict(list)
    for row in candidates: by_night[row["night_id"]].append(row)
    for rows in by_night.values():
        for row in rows:
            others=[other for other in rows if other is not row]
            if not others: continue
            other=min(others,key=lambda value:abs((_dt(value["start_time"])-_dt(row["end_time"])).total_seconds())+60*math.hypot(float(value["centroid_x"])-float(row["centroid_x"]),float(value["centroid_y"])-float(row["centroid_y"])))
            gap=abs((_dt(other["start_time"])-_dt(row["end_time"])).total_seconds()/60); distance=math.hypot(float(other["centroid_x"])-float(row["centroid_x"]),float(other["centroid_y"])-float(row["centroid_y"]))
            if gap<=4 and distance<=16:
                row["possible_fragment_event_id"]=other["event_id"]
                row["suspected_split_event_id"]=other["event_id"]
    if review_all or maximum_review is None or len(candidates)<=maximum_review:
        selected=set(row["event_id"] for row in candidates)
        for row in candidates: row["inclusion_probability"]=1.0
    else:
        frame=pd.DataFrame(candidates)
        frame["score_quartile"]=pd.qcut(pd.to_numeric(frame.peak_score),4,labels=False,duplicates="drop")
        frame["area_quartile"]=pd.qcut(pd.to_numeric(frame.event_area),4,labels=False,duplicates="drop")
        frame["duration_category"]=pd.cut(pd.to_numeric(frame.duration_minutes),[-math.inf,2,6,math.inf],labels=["single","short","long"])
        frame["stratum"]=frame[["season","score_quartile","duration_category","area_quartile"]].astype(str).agg("|".join,axis=1)
        rng=random.Random(seed); chosen=[]
        groups={key:list(indices) for key,indices in frame.groupby("stratum").groups.items()}
        allocation={key:(1 if maximum_review >= len(groups) else 0) for key in groups}
        remaining=maximum_review-sum(allocation.values())
        for key in sorted(groups,key=lambda item:len(groups[item]),reverse=True):
            if remaining<=0: break
            extra=min(len(groups[key])-allocation[key],max(0,round(remaining*len(groups[key])/len(frame))))
            allocation[key]+=extra; remaining-=extra
        while sum(allocation.values())>maximum_review:
            key=max((key for key in allocation if allocation[key]>0),key=lambda item:allocation[item]); allocation[key]-=1
        while sum(allocation.values())<maximum_review:
            key=max(groups,key=lambda item:len(groups[item])-allocation[item]); allocation[key]+=1
        probabilities={}
        for key,indices in groups.items():
            take=min(allocation[key],len(indices)); picks=rng.sample(indices,take); chosen.extend(picks); probabilities[key]=take/len(indices)
        selected=set(frame.loc[chosen,"event_id"])
        stratum_by_event=dict(zip(frame.event_id,frame.stratum))
        for row in candidates: row["inclusion_probability"]=probabilities[stratum_by_event[row["event_id"]]] if row["event_id"] in selected else 0.0
    for row in candidates: row["selected_for_review"]=row["event_id"] in selected
    return sorted(candidates,key=lambda row:row["candidate_id"])
