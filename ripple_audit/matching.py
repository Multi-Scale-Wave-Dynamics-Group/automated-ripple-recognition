"""Track-aware one-to-one manual/automated event reconciliation."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import math
from typing import Any


def _dt(value: Any) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def _bbox_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    ix = max(0.0, min(float(a["bbox_xmax"]), float(b["bbox_xmax"])) - max(float(a["bbox_xmin"]), float(b["bbox_xmin"])))
    iy = max(0.0, min(float(a["bbox_ymax"]), float(b["bbox_ymax"])) - max(float(a["bbox_ymin"]), float(b["bbox_ymin"])))
    inter = ix * iy
    aa = max(0.0, float(a["bbox_xmax"]) - float(a["bbox_xmin"])) * max(0.0, float(a["bbox_ymax"]) - float(a["bbox_ymin"]))
    bb = max(0.0, float(b["bbox_xmax"]) - float(b["bbox_xmin"])) * max(0.0, float(b["bbox_ymax"]) - float(b["bbox_ymin"]))
    return inter / (aa + bb - inter) if aa + bb - inter else 0.0


def candidate_pairs(manual_events: list[dict[str, Any]], automated_events: list[dict[str, Any]],
                    manual_members: list[dict[str, Any]], automated_members: list[dict[str, Any]],
                    *, maximum_timestamp_separation: float, centroid_distance_threshold: float,
                    support_size: int, minimum_spatial_frames: int,
                    minimum_spatial_fraction: float, minimum_temporal_overlap_fraction: float,
                    minimum_overlap_measure: float = 0.0) -> list[dict[str, Any]]:
    by_manual: dict[str, list[dict[str, Any]]] = defaultdict(list); by_auto: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manual_members: by_manual[row["event_id"]].append(row)
    for row in automated_members: by_auto[row["event_id"]].append(row)
    auto_by_night: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in automated_events: auto_by_night[str(event["observing_night"])].append(event)
    half = support_size // 2
    rows: list[dict[str, Any]] = []
    for manual in manual_events:
        m0, m1 = _dt(manual["start_time"]), _dt(manual["end_time"])
        for automated in auto_by_night.get(str(manual["observing_night"]), []):
            a0, a1 = _dt(automated["start_time"]), _dt(automated["end_time"])
            gap = max(0.0, (a0-m1).total_seconds()/60, (m0-a1).total_seconds()/60)
            if gap > maximum_timestamp_separation: continue
            left = by_manual[manual["event_id"]]; right = by_auto[automated["event_id"]]
            right_by_time = {str(row["timestamp"]): row for row in right}
            distances: list[float] = []; overlaps: list[float] = []
            temporal = 0; spatial = 0
            for point in left:
                region = right_by_time.get(str(point["timestamp"]))
                if region is None: continue
                temporal += 1
                distance = math.hypot(float(point["centroid_x"])-float(region["centroid_x"]), float(point["centroid_y"])-float(region["centroid_y"]))
                support = {"bbox_xmin": float(point["centroid_x"])-half, "bbox_ymin": float(point["centroid_y"])-half,
                           "bbox_xmax": float(point["centroid_x"])+half+1, "bbox_ymax": float(point["centroid_y"])+half+1}
                iou = _bbox_iou(support, region); distances.append(distance); overlaps.append(iou)
                # The centroid and support-region criteria are separate gates.
                # In particular, do not use ``distance <= gate OR iou > 0``:
                # that makes centroid-distance sensitivity tests ineffective
                # whenever the large support box touches a region.
                if distance <= centroid_distance_threshold and iou >= minimum_overlap_measure:
                    spatial += 1
            denominator = max(len({str(row["timestamp"]) for row in left}), len({str(row["timestamp"]) for row in right}), 1)
            temporal_fraction = temporal / denominator; spatial_fraction = spatial / temporal if temporal else 0.0
            reasons = []
            if temporal == 0: reasons.append("no_same_timestamp_frame")
            if temporal_fraction < minimum_temporal_overlap_fraction: reasons.append("temporal_overlap_fraction_below_limit")
            if spatial < minimum_spatial_frames: reasons.append("spatial_match_frames_below_limit")
            if spatial_fraction < minimum_spatial_fraction: reasons.append("spatial_match_fraction_below_limit")
            candidate = not reasons
            median_distance = sorted(distances)[len(distances)//2] if distances else math.inf
            score = spatial + temporal_fraction + spatial_fraction + (1/(1+median_distance) if math.isfinite(median_distance) else 0)
            rows.append({
                "manual_event_id": manual["event_id"], "automated_event_id": automated["event_id"],
                "temporal_overlap_frames": temporal, "temporal_overlap_fraction": temporal_fraction,
                "minimum_centroid_distance": min(distances) if distances else "",
                "median_centroid_distance": median_distance if distances else "",
                "maximum_centroid_distance": max(distances) if distances else "",
                "minimum_distance_pixels": min(distances) if distances else "",
                "median_distance_pixels": median_distance if distances else "",
                "spatial_match_frames": spatial, "spatial_match_fraction": spatial_fraction,
                "spatial_overlap_measure": sum(overlaps)/len(overlaps) if overlaps else 0.0,
                "candidate_pair": candidate, "final_match": False,
                "accepted_match": False, "match_score": score if candidate else 0.0,
                "rejection_reason": ";".join(reasons),
            })
    return rows


def one_to_one_match(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Maximum-weight assignment, independently within candidate graph components."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    candidates = [row for row in pairs if row["candidate_pair"]]
    adjacency: dict[str, set[str]] = defaultdict(set)
    for row in candidates:
        m, a = "m:"+row["manual_event_id"], "a:"+row["automated_event_id"]
        adjacency[m].add(a); adjacency[a].add(m)
    seen: set[str] = set(); matched: set[tuple[str, str]] = set()
    for node in sorted(adjacency):
        if node in seen: continue
        stack=[node]; component=set()
        while stack:
            current=stack.pop()
            if current in component: continue
            component.add(current); seen.add(current); stack.extend(adjacency[current]-component)
        manuals=sorted(item[2:] for item in component if item.startswith("m:")); autos=sorted(item[2:] for item in component if item.startswith("a:"))
        matrix=np.zeros((len(manuals),len(autos)),float); lookup={(row["manual_event_id"],row["automated_event_id"]):row for row in candidates}
        for i,m in enumerate(manuals):
            for j,a in enumerate(autos): matrix[i,j]=float(lookup.get((m,a),{}).get("match_score",0))
        rr,cc=linear_sum_assignment(-matrix)
        for i,j in zip(rr,cc):
            if matrix[i,j]>0: matched.add((manuals[i],autos[j]))
    for row in pairs:
        key=(row["manual_event_id"],row["automated_event_id"])
        row["final_match"] = key in matched
        row["accepted_match"] = row["final_match"]
        if row["candidate_pair"] and not row["final_match"]: row["rejection_reason"] = "one_to_one_assignment_conflict"
    return pairs


def accounting(manual_events: list[dict[str, Any]], automated_events: list[dict[str, Any]], pairs: list[dict[str, Any]], group: str | None = None) -> list[dict[str, Any]]:
    matches=[row for row in pairs if row["final_match"]]
    if group is None:
        groups={"overall"}; key=lambda row:"overall"
    else:
        groups={str(row[group]) for row in manual_events}|{str(row[group]) for row in automated_events}; key=lambda row:str(row[group])
    output=[]
    manual_lookup={row["event_id"]:row for row in manual_events}; auto_lookup={row["event_id"]:row for row in automated_events}
    for value in sorted(groups):
        m=[row for row in manual_events if key(row)==value]; a=[row for row in automated_events if key(row)==value]
        k=sum(key(manual_lookup[row["manual_event_id"]])==value and key(auto_lookup[row["automated_event_id"]])==value for row in matches)
        output.append({group or "scope":value,"manual_events":len(m),"automated_events":len(a),"matched_event_pairs":k,
                       "manual_only_events":len(m)-k,"automated_only_candidates":len(a)-k,
                       "manual_catalog_recovery":k/len(m) if m else "","automated_match_fraction":k/len(a) if a else ""})
    return output
