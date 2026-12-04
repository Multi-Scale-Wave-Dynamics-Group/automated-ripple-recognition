"""Deterministic temporal event construction for point and mask detections."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import json
import math
from typing import Any

from .catalogs import season
from .utils import stable_id


def _time(row: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00"))


def link_events(detections: list[dict[str, Any]], *, id_field: str, prefix: str,
                cadence_minutes: float, maximum_missing_frames: int,
                maximum_displacement: float, minimum_spatial_overlap: float = 0.0,
                minimum_frame_count: int = 1,
                maximum_link_gap_minutes: float | None = None,
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Link detections with one member per track per timestamp.

    Pair selection is globally nearest within each frame.  Candidate conflicts
    are retained as possible split/merge flags rather than silently merged.
    """
    rows = sorted((dict(row) for row in detections), key=lambda row: (_time(row), str(row[id_field])))
    tracks: dict[str, list[dict[str, Any]]] = {}; active: set[str] = set(); conflict: set[str] = set()
    by_time: dict[datetime, list[dict[str, Any]]] = defaultdict(list)
    for row in rows: by_time[_time(row)].append(row)
    max_gap = (
        maximum_link_gap_minutes
        if maximum_link_gap_minutes is not None
        else cadence_minutes * (maximum_missing_frames + 1)
    ) + 1e-9
    serial = 0
    for timestamp, frame_rows in sorted(by_time.items()):
        active = {key for key in active if (timestamp - _time(tracks[key][-1])).total_seconds() / 60 <= max_gap}
        candidates: list[tuple[float, str, str, dict[str, Any]]] = []
        candidate_counts: dict[str, int] = defaultdict(int)
        for row in frame_rows:
            for key in active:
                last = tracks[key][-1]; gap = (timestamp - _time(last)).total_seconds() / 60
                if gap <= 0 or gap > max_gap: continue
                distance = math.hypot(float(row["centroid_x"]) - float(last["centroid_x"]), float(row["centroid_y"]) - float(last["centroid_y"]))
                if distance > maximum_displacement: continue
                if minimum_spatial_overlap > 0 and all(name in row and name in last for name in ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")):
                    ix = max(0.0, min(float(row["bbox_xmax"]), float(last["bbox_xmax"])) - max(float(row["bbox_xmin"]), float(last["bbox_xmin"])))
                    iy = max(0.0, min(float(row["bbox_ymax"]), float(last["bbox_ymax"])) - max(float(row["bbox_ymin"]), float(last["bbox_ymin"])))
                    if ix * iy <= 0: continue
                candidates.append((distance, key, str(row[id_field]), row)); candidate_counts[key] += 1; candidate_counts[str(row[id_field])] += 1
        used_tracks: set[str] = set(); used_rows: set[str] = set()
        for _, key, detection_id, row in sorted(candidates, key=lambda item: item[:3]):
            if key in used_tracks or detection_id in used_rows: continue
            tracks[key].append(row); used_tracks.add(key); used_rows.add(detection_id)
            if candidate_counts[key] > 1 or candidate_counts[detection_id] > 1: conflict.add(key)
        for row in frame_rows:
            detection_id = str(row[id_field])
            if detection_id in used_rows: continue
            key = f"{prefix}_tmp_{serial:07d}"; serial += 1; tracks[key] = [row]; active.add(key)
    members: list[dict[str, Any]] = []; events: list[dict[str, Any]] = []
    kept = [(key, track) for key, track in tracks.items() if len(track) >= minimum_frame_count]
    for _, (temporary, track) in enumerate(sorted(kept, key=lambda item: (_time(item[1][0]), item[0]))):
        event_id = stable_id(prefix, *(row[id_field] for row in track))
        track.sort(key=_time); times = [_time(row) for row in track]
        duration = (times[-1] - times[0]).total_seconds() / 60 + cadence_minutes
        xs = [float(row["centroid_x"]) for row in track]; ys = [float(row["centroid_y"]) for row in track]
        scores = [float(row.get("max_score", "nan")) for row in track if str(row.get("max_score", "")).lower() not in ("", "nan", "na")]
        peak = max(track, key=lambda row: float(row.get("max_score", -math.inf))) if scores else track[len(track)//2]
        event = {
            "event_id": event_id, "start_time": times[0].isoformat(), "end_time": times[-1].isoformat(),
            "duration_minutes": duration, "number_frames": len({row["frame_id"] for row in track}),
            "peak_score": max(scores) if scores else "", "median_score": sorted(scores)[len(scores)//2] if scores else "",
            "peak_frame_id": peak["frame_id"], "peak_time": peak["timestamp"],
            "centroid_x": sum(xs)/len(xs), "centroid_y": sum(ys)/len(ys),
            "centroid_track": json.dumps([[row["timestamp"], float(row["centroid_x"]), float(row["centroid_y"])] for row in track]),
            "bbox_xmin": min(float(row.get("bbox_xmin", row["centroid_x"])) for row in track),
            "bbox_ymin": min(float(row.get("bbox_ymin", row["centroid_y"])) for row in track),
            "bbox_xmax": max(float(row.get("bbox_xmax", row["centroid_x"])) for row in track),
            "bbox_ymax": max(float(row.get("bbox_ymax", row["centroid_y"])) for row in track),
            "union_bounding_box": json.dumps([min(float(row.get("bbox_xmin", row["centroid_x"])) for row in track), min(float(row.get("bbox_ymin", row["centroid_y"])) for row in track), max(float(row.get("bbox_xmax", row["centroid_x"])) for row in track), max(float(row.get("bbox_ymax", row["centroid_y"])) for row in track)]),
            "season": season(times[0].month), "observing_night": track[0]["night_id"],
            "event_construction_status": "derived_from_frame_detections",
            "possible_split_or_merge_flag": temporary in conflict,
            "possible_split_flag": temporary in conflict,
            "possible_merge_flag": temporary in conflict,
            "event_area": max(float(row.get("area_pixels", 0)) for row in track),
            "source_annotation_ids": json.dumps([row[id_field] for row in track]),
        }
        if prefix.startswith("automated"):
            event["automated_event_id"] = event_id
        if prefix.startswith("manual"):
            event["manual_event_id"] = event_id
            event["annotation_track"] = event["centroid_track"]
            event["event_definition_source"] = "derived_from_frame_level_points"
        event["number_of_frames"] = event["number_frames"]
        events.append(event)
        for position, row in enumerate(track):
            member={"event_id": event_id, "member_order": position, **row}
            if prefix.startswith("automated"): member["automated_event_id"] = event_id
            if prefix.startswith("manual"): member["manual_event_id"] = event_id
            members.append(member)
    return events, members
