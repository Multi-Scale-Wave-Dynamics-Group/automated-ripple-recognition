"""Spatial clustering, temporal association, event lifetimes, and matching."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Sequence

from .utils import RebuttalError, parse_timestamp


def spatial_clusters(binary: Sequence[Sequence[bool]], *, connectivity: int = 8, minimum_size: int = 1) -> list[dict[str, Any]]:
    """Connected-component clusters with area, centroid, bbox, and pixel list."""
    if not binary or not binary[0] or any(len(row) != len(binary[0]) for row in binary):
        raise ValueError("binary map must be a non-empty rectangle")
    if connectivity not in {4, 8} or minimum_size < 1:
        raise ValueError("connectivity must be 4/8 and minimum_size positive")
    height, width = len(binary), len(binary[0])
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    visited: set[tuple[int, int]] = set()
    clusters = []
    for y in range(height):
        for x in range(width):
            if not binary[y][x] or (x, y) in visited:
                continue
            stack, pixels = [(x, y)], []
            visited.add((x, y))
            while stack:
                xx, yy = stack.pop()
                pixels.append((xx, yy))
                for dx, dy in offsets:
                    nx, ny = xx + dx, yy + dy
                    if 0 <= nx < width and 0 <= ny < height and binary[ny][nx] and (nx, ny) not in visited:
                        visited.add((nx, ny)); stack.append((nx, ny))
            if len(pixels) >= minimum_size:
                clusters.append({
                    "area": len(pixels),
                    "centroid_x": sum(p[0] for p in pixels) / len(pixels),
                    "centroid_y": sum(p[1] for p in pixels) / len(pixels),
                    "bbox_xmin": min(p[0] for p in pixels),
                    "bbox_ymin": min(p[1] for p in pixels),
                    "bbox_xmax": max(p[0] for p in pixels) + 1,
                    "bbox_ymax": max(p[1] for p in pixels) + 1,
                    "pixels": pixels,
                })
    return clusters


def centroid_distance(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    try:
        return math.hypot(float(left["centroid_x"]) - float(right["centroid_x"]), float(left["centroid_y"]) - float(right["centroid_y"]))
    except (KeyError, TypeError, ValueError):
        return math.nan


def bbox_iou(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    names = ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")
    try:
        a = [float(left[name]) for name in names]
        b = [float(right[name]) for name in names]
    except (KeyError, TypeError, ValueError):
        return math.nan
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a, area_b = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]), max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else math.nan


def associate_temporally(
    detections: Iterable[Mapping[str, Any]],
    *,
    cadence_minutes: float,
    allowed_missing_frames: int,
    centroid_distance_pixels: float | None = None,
    centroid_speed_pixels_per_minute: float | None = None,
    minimum_iou: float | None = None,
) -> list[dict[str, Any]]:
    """Link detections using deterministic globally-nearest active-track pairs.

    At each timestamp, candidate detection/track pairs are sorted by centroid
    distance then IDs; each detection and track can be used at most once.
    """
    if cadence_minutes <= 0 or allowed_missing_frames < 0:
        raise ValueError("invalid cadence or temporal gap")
    if centroid_speed_pixels_per_minute is not None and centroid_speed_pixels_per_minute <= 0:
        raise ValueError("centroid speed must be positive")
    if centroid_distance_pixels is not None and centroid_speed_pixels_per_minute is not None:
        raise ValueError("use either a fixed centroid distance or a speed-scaled distance")
    rows = [dict(row) for row in detections]
    for index, row in enumerate(rows):
        row.setdefault("detection_id", f"d{index:06d}")
        row["_time"] = parse_timestamp(str(row["timestamp"]))
    rows.sort(key=lambda row: (row["_time"], str(row["detection_id"])))
    tracks: dict[str, list[dict[str, Any]]] = {}
    active_tracks: set[str] = set()
    next_id = 0
    by_time: dict[datetime, list[dict[str, Any]]] = {}
    for row in rows:
        by_time.setdefault(row["_time"], []).append(row)
    max_gap = cadence_minutes * (allowed_missing_frames + 1) + 1e-9
    for timestamp in sorted(by_time):
        frame = by_time[timestamp]
        # Once a track is older than the allowed gap it can never become
        # eligible again because timestamps are processed monotonically.
        # Removing it from the active search avoids archive-scale O(F*T)
        # scans over every track ever created.
        active_tracks = {
            event_id for event_id in active_tracks
            if (timestamp - tracks[event_id][-1]["_time"]).total_seconds() / 60 <= max_gap
        }
        candidates: list[tuple[float, str, str, dict[str, Any]]] = []
        for row in frame:
            for event_id in active_tracks:
                track = tracks[event_id]
                last = track[-1]
                gap = (timestamp - last["_time"]).total_seconds() / 60
                if gap <= 0 or gap > max_gap:
                    continue
                distance, iou = centroid_distance(last, row), bbox_iou(last, row)
                if centroid_distance_pixels is not None and (not math.isfinite(distance) or distance > centroid_distance_pixels):
                    continue
                if centroid_speed_pixels_per_minute is not None and (
                    not math.isfinite(distance)
                    or distance > centroid_speed_pixels_per_minute * gap
                ):
                    continue
                if minimum_iou is not None and (not math.isfinite(iou) or iou < minimum_iou):
                    continue
                candidates.append((distance if math.isfinite(distance) else 0.0, event_id, str(row["detection_id"]), row))
        used_tracks: set[str] = set()
        used_detections: set[str] = set()
        for _, event_id, detection_id, row in sorted(candidates, key=lambda item: item[:3]):
            if event_id in used_tracks or detection_id in used_detections:
                continue
            tracks[event_id].append(row); used_tracks.add(event_id); used_detections.add(detection_id)
        for row in frame:
            if str(row["detection_id"]) not in used_detections:
                event_id = f"event_{next_id:06d}"; next_id += 1
                tracks[event_id] = [row]
                active_tracks.add(event_id)
    output = []
    for event_id, track in tracks.items():
        for row in track:
            clean = {key: value for key, value in row.items() if key != "_time"}
            clean["event_id"] = event_id
            output.append(clean)
    return sorted(output, key=lambda row: (row["timestamp"], row["detection_id"]))


def event_catalog(linked: Iterable[Mapping[str, Any]], *, cadence_minutes: float, inclusive_duration: bool = True) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for original in linked:
        row = dict(original)
        if not row.get("event_id"):
            raise RebuttalError("linked detection missing event_id")
        grouped.setdefault(str(row["event_id"]), []).append(row)
    events = []
    for event_id, rows in sorted(grouped.items()):
        rows.sort(key=lambda row: parse_timestamp(str(row["timestamp"])))
        start, end = parse_timestamp(str(rows[0]["timestamp"])), parse_timestamp(str(rows[-1]["timestamp"]))
        duration = (end - start).total_seconds() / 60 + (cadence_minutes if inclusive_duration else 0)
        finite_scores = [float(row["score"]) for row in rows if row.get("score") not in (None, "", "NA")]
        events.append({
            "event_id": event_id,
            "start_time": start.isoformat(),
            "end_time": end.isoformat(),
            "duration_minutes": duration,
            "n_detections": len(rows),
            "centroid_x": sum(float(row["centroid_x"]) for row in rows) / len(rows),
            "centroid_y": sum(float(row["centroid_y"]) for row in rows) / len(rows),
            "score": max(finite_scores) if finite_scores else None,
            "bbox_xmin": min(float(row.get("bbox_xmin", row["centroid_x"])) for row in rows),
            "bbox_ymin": min(float(row.get("bbox_ymin", row["centroid_y"])) for row in rows),
            "bbox_xmax": max(float(row.get("bbox_xmax", row["centroid_x"])) for row in rows),
            "bbox_ymax": max(float(row.get("bbox_ymax", row["centroid_y"])) for row in rows),
        })
    return events


def temporal_overlap_minutes(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    start = max(parse_timestamp(str(left["start_time"])), parse_timestamp(str(right["start_time"])))
    end = min(parse_timestamp(str(left["end_time"])), parse_timestamp(str(right["end_time"])))
    return max(0.0, (end - start).total_seconds() / 60)


def temporal_gap_minutes(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    a0, a1 = parse_timestamp(str(left["start_time"])), parse_timestamp(str(left["end_time"]))
    b0, b1 = parse_timestamp(str(right["start_time"])), parse_timestamp(str(right["end_time"]))
    if a1 < b0:
        return (b0 - a1).total_seconds() / 60
    if b1 < a0:
        return (a0 - b1).total_seconds() / 60
    return 0.0


def _maximum_assignment(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Maximum-weight rectangular assignment using a pure-Python Hungarian algorithm."""
    if not weights or not weights[0]:
        return []
    rows, cols = len(weights), len(weights[0])
    n = max(rows, cols)
    maximum = max(max(row) for row in weights)
    cost = [[maximum - (weights[i][j] if i < rows and j < cols else 0.0) for j in range(n)] for i in range(n)]
    u, v, p, way = [0.0] * (n + 1), [0.0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0; minimum = [math.inf] * (n + 1); used = [False] * (n + 1)
        while True:
            used[j0] = True; i0 = p[j0]; delta = math.inf; j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    current = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if current < minimum[j]: minimum[j], way[j] = current, j0
                    if minimum[j] < delta: delta, j1 = minimum[j], j
            for j in range(n + 1):
                if used[j]: u[p[j]] += delta; v[j] -= delta
                else: minimum[j] -= delta
            j0 = j1
            if p[j0] == 0: break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0: break
    return [(p[j] - 1, j - 1) for j in range(1, n + 1) if p[j] and p[j] <= rows and j <= cols]


def match_catalogs(
    manual_events: Iterable[Mapping[str, Any]],
    automated_events: Iterable[Mapping[str, Any]],
    *,
    maximum_temporal_gap_minutes: float,
    maximum_centroid_distance: float | None,
    minimum_iou: float | None,
    minimum_overlapping_frames: int = 0,
    cadence_minutes: float = 2.0,
    include_all_rejected: bool = True,
) -> list[dict[str, Any]]:
    """Construct candidate pairs and apply maximum-weight one-to-one matching.

    Every Cartesian pair is returned with its measured values and rejection
    reason. Candidate score favors temporal overlap, IoU, and proximity.
    """
    manual, automated = [dict(row) for row in manual_events], [dict(row) for row in automated_events]
    positive_weights: dict[tuple[int, int], float] = {}
    details: dict[tuple[int, int], dict[str, Any]] = {}
    for i, left in enumerate(manual):
        for j, right in enumerate(automated):
            gap = temporal_gap_minutes(left, right)
            # Archive runs can contain tens of thousands of automated events.
            # Pairs outside the temporal gate cannot match, so callers may
            # omit their Cartesian-product rows while retaining explicit
            # unmatched-event records below.
            if not include_all_rejected and gap > maximum_temporal_gap_minutes:
                continue
            overlap = temporal_overlap_minutes(left, right)
            frames = int(math.floor(overlap / cadence_minutes + 1e-9)) + (1 if overlap >= 0 and gap == 0 else 0)
            distance, iou = centroid_distance(left, right), bbox_iou(left, right)
            reasons = []
            if gap > maximum_temporal_gap_minutes: reasons.append("temporal_gap_exceeds_limit")
            if frames < minimum_overlapping_frames: reasons.append("insufficient_overlapping_frames")
            if maximum_centroid_distance is not None and (not math.isfinite(distance) or distance > maximum_centroid_distance): reasons.append("centroid_distance_exceeds_limit")
            if minimum_iou is not None and (not math.isfinite(iou) or iou < minimum_iou): reasons.append("iou_below_limit")
            score = 0.0
            if not reasons:
                proximity = 1.0 if maximum_centroid_distance in (None, 0) or not math.isfinite(distance) else max(0.0, 1 - distance / maximum_centroid_distance)
                spatial = iou if math.isfinite(iou) else 0.0
                score = 1.0 + overlap / max(cadence_minutes, 1e-12) + proximity + spatial
                positive_weights[(i, j)] = score
            details[(i, j)] = {
                "manual_event_id": left["event_id"], "automated_event_id": right["event_id"],
                "temporal_overlap_minutes": overlap, "temporal_gap_minutes": gap,
                "overlapping_frame_count": frames, "centroid_distance": distance,
                "spatial_iou": iou, "matching_score": score,
                "candidate": not reasons, "rejection_reason": ";".join(reasons),
            }
    # Solve each connected candidate component independently. This is exactly
    # equivalent to one global bipartite assignment, without allocating a
    # max(M,N)^2 matrix when most event pairs are temporally impossible.
    left_neighbors: dict[int, set[int]] = {}
    right_neighbors: dict[int, set[int]] = {}
    for i, j in positive_weights:
        left_neighbors.setdefault(i, set()).add(j)
        right_neighbors.setdefault(j, set()).add(i)
    chosen: set[tuple[int, int]] = set()
    unseen = set(left_neighbors)
    while unseen:
        seed = min(unseen)
        component_left, component_right = {seed}, set()
        pending_left, pending_right = [seed], []
        while pending_left or pending_right:
            while pending_left:
                i = pending_left.pop()
                for j in left_neighbors.get(i, ()):
                    if j not in component_right:
                        component_right.add(j); pending_right.append(j)
            while pending_right:
                j = pending_right.pop()
                for i in right_neighbors.get(j, ()):
                    if i not in component_left:
                        component_left.add(i); pending_left.append(i)
        unseen.difference_update(component_left)
        left_ids, right_ids = sorted(component_left), sorted(component_right)
        weights = [[positive_weights.get((i, j), 0.0) for j in right_ids] for i in left_ids]
        for local_i, local_j in _maximum_assignment(weights):
            i, j = left_ids[local_i], right_ids[local_j]
            if positive_weights.get((i, j), 0.0) > 0:
                chosen.add((i, j))
    rows = []
    for key, row in details.items():
        row["matched"] = key in chosen
        if row["candidate"] and key not in chosen:
            row["rejection_reason"] = "one_to_one_assignment_conflict"
        rows.append(row)
    if not include_all_rejected:
        represented_manual = {i for i, _ in details}
        represented_automated = {j for _, j in details}
        for i, event in enumerate(manual):
            if i not in represented_manual:
                rows.append({"manual_event_id": event["event_id"], "automated_event_id": "",
                             "temporal_overlap_minutes": 0.0, "temporal_gap_minutes": math.nan,
                             "overlapping_frame_count": 0, "centroid_distance": math.nan,
                             "spatial_iou": math.nan, "matching_score": 0.0,
                             "candidate": False, "matched": False, "rejection_reason": "no_temporal_candidate"})
        for j, event in enumerate(automated):
            if j not in represented_automated:
                rows.append({"manual_event_id": "", "automated_event_id": event["event_id"],
                             "temporal_overlap_minutes": 0.0, "temporal_gap_minutes": math.nan,
                             "overlapping_frame_count": 0, "centroid_distance": math.nan,
                             "spatial_iou": math.nan, "matching_score": 0.0,
                             "candidate": False, "matched": False, "rejection_reason": "no_temporal_candidate"})
    return rows


def event_metrics(match_rows: Iterable[Mapping[str, Any]], manual_count: int, automated_count: int) -> dict[str, Any]:
    accepted = [row for row in match_rows if bool(row.get("matched"))]
    matched_manual = len({row["manual_event_id"] for row in accepted})
    matched_auto = len({row["automated_event_id"] for row in accepted})
    return {
        "manual_events": manual_count,
        "automated_events": automated_count,
        "matched_events": len(accepted),
        "manual_only_events": manual_count - matched_manual,
        "automated_only_candidates": automated_count - matched_auto,
        "manual_catalog_recovery": matched_manual / manual_count if manual_count else None,
        "automated_match_fraction": matched_auto / automated_count if automated_count else None,
    }
