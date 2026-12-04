from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .io import read_csv, stable_id, write_csv


def convert_archive_coordinate(source_x: float, source_y: float, display_width: int,
                               source_to_display_scale: float = 1.0) -> tuple[float, float]:
    """Convert one-based pre-rotation archive coordinates exactly once.

    The canonical 90-degree display convention is x'=width-y and y'=width-x.
    ``source_to_display_scale`` supports explicitly documented higher-resolution
    annotation grids (for example 2 for 1024-to-512); it must be applied once.
    """
    if source_to_display_scale <= 0:
        raise ValueError("source_to_display_scale must be positive")
    return (display_width - source_y / source_to_display_scale,
            display_width - source_x / source_to_display_scale)


def decode_rle(value: str):
    import numpy as np
    encoded = json.loads(value)
    shape = tuple(map(int, encoded["shape"]))
    flat = np.zeros(shape[0] * shape[1], dtype=bool)
    for start, length in encoded["runs"]:
        flat[int(start):int(start) + int(length)] = True
    return flat.reshape(shape)


def manual_support(x: float, y: float, shape: tuple[int, int], half: int = 20):
    import numpy as np
    height, width = shape
    cx, cy = int(round(x)), int(round(y))
    mask = np.zeros(shape, dtype=bool)
    if not (0 <= cx - half and cx + half < width and 0 <= cy - half and cy + half < height):
        return mask
    mask[cy - half:cy + half + 1, cx - half:cx + half + 1] = True
    return mask


def roi_mask(shape: tuple[int, int], center=(212.5, 203.5), radius=100.0):
    import numpy as np
    yy, xx = np.indices(shape)
    return (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius ** 2


def maximum_cardinality(overlap):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if not overlap.size:
        return []
    reward = np.where(overlap > 0, 1_000_000 + overlap, 0)
    left, right = linear_sum_assignment(reward, maximize=True)
    return [(int(i), int(j)) for i, j in zip(left, right) if overlap[i, j] > 0]


def point_to_support_distance(x: float, y: float, mx: float, my: float, half: int = 20) -> float:
    dx, dy = max(abs(x - mx) - half, 0.0), max(abs(y - my) - half, 0.0)
    return math.hypot(dx, dy)


def reproduce(manual_path: Path, frames_path: Path, detections_path: Path,
              output: Path, seed: int = 42) -> dict[str, Any]:
    import numpy as np
    manual, frames, detections = read_csv(manual_path), read_csv(frames_path), read_csv(detections_path)
    frame_lookup = {row["frame_id"]: row for row in frames}
    detection_lookup = {row["frame_detection_id"]: row for row in detections}
    shape = (int(detections[0]["image_height"]), int(detections[0]["image_width"]))
    roi = roi_mask(shape)
    by_manual: dict[str, list[tuple[dict[str, str], Any]]] = defaultdict(list)
    by_model: dict[str, list[tuple[dict[str, str], Any]]] = defaultdict(list)
    for row in manual:
        support = manual_support(float(row["centroid_x"]), float(row["centroid_y"]), shape)
        if support.sum() == 1681 and not np.any(support & ~roi):
            by_manual[row["frame_id"]].append((row, support))
    for row in detections:
        mask = decode_rle(row["mask_rle"])
        if mask.shape == shape and np.any(mask) and not np.any(mask & ~roi):
            by_model[row["frame_id"]].append((row, mask))

    manual_rows, model_rows, matches = [], [], []
    for frame_id in sorted(by_manual):
        frame = frame_lookup[frame_id]
        if not frame["inference_status"].startswith("created"):
            continue
        marks, models = by_manual[frame_id], by_model.get(frame_id, [])
        overlap = np.zeros((len(marks), len(models)), dtype=int)
        for i, (_, support) in enumerate(marks):
            for j, (_, mask) in enumerate(models):
                overlap[i, j] = int((support & mask).sum())
        pairs = maximum_cardinality(overlap)
        paired_m, paired_a = {i for i, _ in pairs}, {j for _, j in pairs}
        for i, j in pairs:
            mark, model = marks[i][0], models[j][0]
            matches.append({
                "frame_id": frame_id, "timestamp": frame["timestamp"],
                "manual_annotation_id": mark["manual_annotation_id"],
                "component_id": model["frame_detection_id"],
                "support_overlap_pixels": int(overlap[i, j]),
                "centroid_distance_pixels": math.hypot(
                    float(mark["centroid_x"]) - float(model["centroid_x"]),
                    float(mark["centroid_y"]) - float(model["centroid_y"])),
                "matching_rule": "maximum-cardinality one-to-one same-frame assignment among nonzero mask/support overlaps",
            })
        for i, (mark, support) in enumerate(marks):
            ys, xs = np.nonzero(support)
            manual_rows.append({
                "manual_annotation_id": mark["manual_annotation_id"], "frame_id": frame_id,
                "source_file": mark["source_filename"], "timestamp": mark["timestamp"],
                "observing_night": mark["observing_night"], "season": mark["season"],
                "centroid_x": mark["centroid_x"], "centroid_y": mark["centroid_y"],
                "support_xmin": int(xs.min()), "support_ymin": int(ys.min()),
                "support_xmax": int(xs.max()) + 1, "support_ymax": int(ys.max()) + 1,
                "support_width": 41, "support_height": 41, "roi_eligible": True,
                "inference_available": True,
                "matched_component_id": next((models[j][0]["frame_detection_id"] for x, j in pairs if x == i), ""),
                "object_status": "matched" if i in paired_m else "unmatched_manual_object",
            })
        frame_manual = [item[0] for item in marks]
        for j, (model, mask) in enumerate(models):
            component_id = model["frame_detection_id"]
            candidate_id = "R100_" + hashlib.sha256(component_id.encode()).hexdigest()[:10].upper()
            mask_path = output / "component_masks" / f"{component_id}.npz"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(mask_path, mask=mask)
            nearest = min(frame_manual, key=lambda row: math.hypot(
                float(row["centroid_x"]) - float(model["centroid_x"]),
                float(row["centroid_y"]) - float(model["centroid_y"]))) if frame_manual else None
            match_id = next((marks[i][0]["manual_annotation_id"] for i, x in pairs if x == j), "")
            row = {
                "candidate_id": candidate_id if j not in paired_a else "",
                "component_id": component_id, "frame_id": frame_id,
                "source_file": model["source_filename"], "timestamp": model["timestamp"],
                "observing_night": model["observing_night"],
                "season": datetime.fromisoformat(model["timestamp"]).strftime("%m"),
                "centroid_x": model["centroid_x"], "centroid_y": model["centroid_y"],
                "bbox_xmin": model["bbox_xmin"], "bbox_ymin": model["bbox_ymin"],
                "bbox_xmax": model["bbox_xmax"], "bbox_ymax": model["bbox_ymax"],
                "clipped_area": model["area_pixels"], "original_area": model["preclip_area_pixels"],
                "original_eccentricity": model["preclip_eccentricity"],
                "maximum_model_score": model["max_score"], "mean_model_score": model["mean_score"],
                "distance_from_roi_center": math.hypot(float(model["centroid_x"]) - 212.5,
                                                       float(model["centroid_y"]) - 203.5),
                "nearest_manual_annotation_id": nearest["manual_annotation_id"] if nearest else "",
                "nearest_manual_support_distance": point_to_support_distance(
                    float(model["centroid_x"]), float(model["centroid_y"]),
                    float(nearest["centroid_x"]), float(nearest["centroid_y"])) if nearest else "",
                "number_manual_annotations_in_frame": len(frame_manual),
                "component_mask_path": str(mask_path.resolve()),
                "score_map_path": model["score_cache_path"],
                "image_availability": Path(model["source_filename"]).is_file(),
                "predecessor_availability": Path(model["previous_source_filename"]).is_file(),
                "matched_manual_annotation_id": match_id,
                "candidate_status": "matched" if j in paired_a else "unadjudicated_automated_candidate",
            }
            # Map month number to the fixed manuscript seasons.
            month = int(row["season"])
            row["season"] = ("winter" if month in (12, 1, 2) else "spring" if month in (3, 4, 5)
                             else "summer" if month in (6, 7, 8) else "autumn")
            model_rows.append(row)

    unmatched = [row for row in model_rows if row["candidate_status"] == "unadjudicated_automated_candidate"]
    write_csv(output / "catalogs/manual_objects.csv", manual_rows)
    write_csv(output / "catalogs/model_components.csv", model_rows)
    write_csv(output / "catalogs/object_matches.csv", matches)
    write_csv(output / "catalogs/unmatched_components.csv", unmatched)
    return {
        "eligible_manual_objects": len(manual_rows), "eligible_model_components": len(model_rows),
        "matched_pairs": len(matches), "unmatched_components": len(unmatched),
        "accounting_identity": len(matches) + len(unmatched) == len(model_rows),
    }


def group_candidates(rows: list[dict[str, str]], output: Path, distance: float = 30.0) -> list[dict[str, Any]]:
    from datetime import datetime
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    for i, left in enumerate(rows):
        lt = datetime.fromisoformat(left["timestamp"])
        for j in range(i + 1, len(rows)):
            right = rows[j]
            if left["observing_night"] != right["observing_night"]:
                continue
            seconds = abs((datetime.fromisoformat(right["timestamp"]) - lt).total_seconds())
            if seconds > 121.5:
                continue
            d = math.hypot(float(left["centroid_x"]) - float(right["centroid_x"]),
                           float(left["centroid_y"]) - float(right["centroid_y"]))
            if d <= distance:
                union(i, j)
    groups = {root: stable_id("VG", 42, rows[root]["candidate_id"], 10) for root in {find(i) for i in range(len(rows))}}
    result = [{**row, "visual_sequence_group": groups[find(i)],
               "grouping_rule": "same night; <=121.5 s; centroid distance <=30 pixels; display deduplication only"}
              for i, row in enumerate(rows)]
    write_csv(output / "catalogs/candidate_sequence_groups.csv", result)
    return result
