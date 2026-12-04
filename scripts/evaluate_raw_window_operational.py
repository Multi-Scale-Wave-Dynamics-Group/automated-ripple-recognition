#!/usr/bin/env python3
"""Evaluate a raw-window-center detector on a manual-positive development cohort.

Detection is independent of manual locations: all stride-grid centers inside
the ROI with model score above threshold are clustered. Manual supports are
used only after detection for same-frame evaluation.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-outcomes", type=Path, required=True)
    parser.add_argument("--overlay-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--patch-size", type=int, default=41)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--image-height", type=int, default=408)
    parser.add_argument("--image-width", type=int, default=426)
    parser.add_argument("--roi-center-x", type=float, default=212.5)
    parser.add_argument("--roi-center-y", type=float, default=203.5)
    parser.add_argument("--roi-radius", type=float, default=100.0)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(
    path: Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    materialized = list(rows)
    fields = fieldnames or (list(materialized[0]) if materialized else [])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(materialized)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return center - radius, center + radius


def maximum_cardinality_pairs(
    marks: list[dict[str, str]],
    candidates: list[dict[str, Any]],
    half_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if not marks or not candidates:
        return [], []
    overlap_counts = np.zeros((len(marks), len(candidates)), dtype=int)
    maximum_scores = np.zeros_like(overlap_counts, dtype=float)
    candidate_edges: list[dict[str, Any]] = []
    for manual_index, mark in enumerate(marks):
        x = int(round(float(mark["centroid_x"])))
        y = int(round(float(mark["centroid_y"])))
        for candidate_index, candidate in enumerate(candidates):
            count = sum(
                x - half_size <= center_x <= x + half_size
                and y - half_size <= center_y <= y + half_size
                for center_x, center_y in candidate["centers"]
            )
            if count:
                overlap_counts[manual_index, candidate_index] = count
                maximum_scores[manual_index, candidate_index] = candidate["max_model_score"]
                candidate_edges.append(
                    {
                        "manual_annotation_id": mark["manual_annotation_id"],
                        "candidate_id": candidate["candidate_id"],
                        "positive_window_centers_inside_manual_support": count,
                        "candidate_max_model_score": candidate["max_model_score"],
                    }
                )
    if not overlap_counts.any():
        return [], candidate_edges
    # The cardinality bonus exceeds every possible sum of tie-break rewards.
    cardinality_bonus = float(overlap_counts.sum() + len(marks) + len(candidates) + 1)
    reward = (overlap_counts > 0).astype(float) * cardinality_bonus
    reward += overlap_counts
    reward += maximum_scores * 1.0e-3
    manual_indices, candidate_indices = linear_sum_assignment(reward, maximize=True)
    pairs = []
    for manual_index, candidate_index in zip(manual_indices, candidate_indices):
        count = int(overlap_counts[manual_index, candidate_index])
        if count <= 0:
            continue
        mark = marks[int(manual_index)]
        candidate = candidates[int(candidate_index)]
        pairs.append(
            {
                "frame_id": mark["frame_id"],
                "timestamp": mark["timestamp"],
                "manual_annotation_id": mark["manual_annotation_id"],
                "candidate_id": candidate["candidate_id"],
                "positive_window_centers_inside_manual_support": count,
                "candidate_max_model_score": candidate["max_model_score"],
                "matching_rule": "maximum-cardinality one-to-one assignment; positive edge when a clustered raw-window center lies inside the manual 41x41 support",
            }
        )
    return pairs, candidate_edges


def main() -> None:
    args = parse_args()
    if not 0 < args.threshold < 1:
        raise ValueError("threshold must be between zero and one")
    if args.patch_size % 2 != 1:
        raise ValueError("patch size must be odd")

    import numpy as np
    from scipy.ndimage import label

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manual_rows = read_csv(args.manual_outcomes)
    overlay_rows = read_csv(args.overlay_manifest)
    overlays = {row["frame_id"]: row for row in overlay_rows}
    by_frame: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manual_rows:
        by_frame[row["frame_id"]].append(row)

    half = args.patch_size // 2
    all_candidates: list[dict[str, Any]] = []
    all_pairs: list[dict[str, Any]] = []
    all_edges: list[dict[str, Any]] = []
    manual_outputs: list[dict[str, Any]] = []
    frame_outputs: list[dict[str, Any]] = []
    raw_local_positive_objects = 0
    raw_local_positive_frames = 0

    for frame_id, marks in sorted(by_frame.items()):
        overlay = overlays[frame_id]
        if not overlay["inference_status"].startswith("created"):
            raise RuntimeError(f"manual outcome frame lacks inference: {frame_id}")
        cache_path = Path(overlay["score_cache_path"])
        with np.load(cache_path) as stored:
            score_grid = stored["score_grid"]
        grid_y, grid_x = np.indices(score_grid.shape)
        center_x = grid_x * args.stride + half
        center_y = grid_y * args.stride + half
        inside_roi = (
            (center_x - args.roi_center_x) ** 2
            + (center_y - args.roi_center_y) ** 2
            <= args.roi_radius**2
        )
        positive = (score_grid > args.threshold) & inside_roi
        labels, number = label(positive, structure=np.ones((3, 3), dtype=int))
        candidates: list[dict[str, Any]] = []
        for component_label in range(1, number + 1):
            locations = np.argwhere(labels == component_label)
            centers = [
                (int(center_x[row, column]), int(center_y[row, column]))
                for row, column in locations
            ]
            scores = np.array(
                [float(score_grid[row, column]) for row, column in locations],
                dtype=float,
            )
            weights = scores / scores.sum()
            weighted_x = float(sum(value[0] * weight for value, weight in zip(centers, weights)))
            weighted_y = float(sum(value[1] * weight for value, weight in zip(centers, weights)))
            identifier = "raw_window_candidate_" + hashlib.sha256(
                f"{frame_id}|{args.threshold}|{centers}".encode()
            ).hexdigest()[:14]
            candidate = {
                "candidate_id": identifier,
                "frame_id": frame_id,
                "timestamp": marks[0]["timestamp"],
                "positive_window_count": len(centers),
                "max_model_score": float(scores.max()),
                "mean_model_score": float(scores.mean()),
                "score_weighted_center_x": weighted_x,
                "score_weighted_center_y": weighted_y,
                "center_xmin": min(point[0] for point in centers),
                "center_xmax": max(point[0] for point in centers),
                "center_ymin": min(point[1] for point in centers),
                "center_ymax": max(point[1] for point in centers),
                "window_centers_json": json.dumps(centers, separators=(",", ":")),
                "centers": centers,
            }
            candidates.append(candidate)

        pairs, edges = maximum_cardinality_pairs(marks, candidates, half)
        matched_manual = {row["manual_annotation_id"] for row in pairs}
        matched_candidates = {row["candidate_id"] for row in pairs}
        frame_raw_positive = False
        for mark in marks:
            x = int(round(float(mark["centroid_x"])))
            y = int(round(float(mark["centroid_y"])))
            local = (
                (center_x >= x - half)
                & (center_x <= x + half)
                & (center_y >= y - half)
                & (center_y <= y + half)
            )
            raw_max = float(score_grid[local].max())
            raw_positive = raw_max > args.threshold
            raw_local_positive_objects += int(raw_positive)
            frame_raw_positive |= raw_positive
            manual_outputs.append(
                {
                    "frame_id": frame_id,
                    "timestamp": mark["timestamp"],
                    "manual_annotation_id": mark["manual_annotation_id"],
                    "centroid_x": mark["centroid_x"],
                    "centroid_y": mark["centroid_y"],
                    "raw_local_max_model_score": raw_max,
                    "raw_local_score_above_threshold": raw_positive,
                    "matched_candidate_id": next(
                        (
                            row["candidate_id"]
                            for row in pairs
                            if row["manual_annotation_id"] == mark["manual_annotation_id"]
                        ),
                        "",
                    ),
                    "one_to_one_outcome": (
                        "matched" if mark["manual_annotation_id"] in matched_manual else "unmatched"
                    ),
                }
            )
        raw_local_positive_frames += int(frame_raw_positive)

        for candidate in candidates:
            public = {key: value for key, value in candidate.items() if key != "centers"}
            public["one_to_one_outcome"] = (
                "matched" if candidate["candidate_id"] in matched_candidates else "unadjudicated_candidate"
            )
            all_candidates.append(public)
        for edge in edges:
            all_edges.append({"frame_id": frame_id, "timestamp": marks[0]["timestamp"], **edge})
        all_pairs.extend(pairs)
        frame_outputs.append(
            {
                "frame_id": frame_id,
                "timestamp": marks[0]["timestamp"],
                "manual_object_count": len(marks),
                "raw_window_candidate_count": len(candidates),
                "candidate_manual_edges_before_assignment": len(edges),
                "one_to_one_matched_pairs": len(pairs),
                "raw_local_positive": frame_raw_positive,
                "frame_spatially_matched": bool(pairs),
            }
        )

    matched_frames = sum(bool(row["frame_spatially_matched"]) for row in frame_outputs)
    matched_objects = len(all_pairs)
    matched_candidates = {row["candidate_id"] for row in all_pairs}
    unmatched_candidates = len(all_candidates) - len(matched_candidates)
    frames_total = len(frame_outputs)
    objects_total = len(manual_rows)
    candidates_total = len(all_candidates)
    frame_interval = wilson(matched_frames, frames_total)
    object_interval = wilson(matched_objects, objects_total)

    write_csv(output / "frame_level_outcomes.csv", frame_outputs)
    write_csv(output / "manual_object_outcomes.csv", manual_outputs)
    write_csv(output / "raw_window_candidates.csv", all_candidates)
    write_csv(output / "candidate_manual_edges.csv", all_edges)
    write_csv(output / "one_to_one_matches.csv", all_pairs)
    write_csv(
        output / "unmatched_candidates.csv",
        (
            row
            for row in all_candidates
            if row["candidate_id"] not in matched_candidates
        ),
    )

    summary = {
        "status": "COMPLETE_DEVELOPMENT_DIAGNOSTIC",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": {
            "manual_locations_used_during_detection": False,
            "candidate_rule": "all raw stride-grid centers inside radius-100 ROI with model score > 0.95",
            "candidate_grouping": "8-connected clustering on the stride-5 score grid",
            "matching": "maximum-cardinality one-to-one; a positive edge requires at least one candidate center inside the manual 41x41 support",
            "threshold": args.threshold,
            "patch_size": args.patch_size,
            "stride": args.stride,
            "roi_center_xy": [args.roi_center_x, args.roi_center_y],
            "roi_radius": args.roi_radius,
        },
        "inputs": {
            "manual_outcomes": str(args.manual_outcomes.resolve()),
            "manual_outcomes_sha256": sha256(args.manual_outcomes),
            "overlay_manifest": str(args.overlay_manifest.resolve()),
            "overlay_manifest_sha256": sha256(args.overlay_manifest),
        },
        "evaluated_manual_positive_frames": frames_total,
        "raw_local_positive_frames": raw_local_positive_frames,
        "raw_local_frame_rate": raw_local_positive_frames / frames_total,
        "one_to_one_spatially_matched_frames": matched_frames,
        "operational_frame_recovery": matched_frames / frames_total,
        "operational_frame_recovery_wilson95": list(frame_interval),
        "eligible_manual_objects": objects_total,
        "raw_local_positive_manual_objects": raw_local_positive_objects,
        "raw_local_manual_object_rate": raw_local_positive_objects / objects_total,
        "one_to_one_matched_manual_objects": matched_objects,
        "manual_object_recall": matched_objects / objects_total,
        "manual_object_recall_wilson95": list(object_interval),
        "raw_window_candidate_clusters": candidates_total,
        "matched_candidate_clusters": len(matched_candidates),
        "unmatched_candidate_clusters": unmatched_candidates,
        "candidate_match_fraction": (
            len(matched_candidates) / candidates_total if candidates_total else None
        ),
        "unavailable_metrics": [
            "frame specificity",
            "frame false-positive rate",
            "frame accuracy",
            "frame precision",
            "frame F1",
            "object precision",
        ],
        "limitations": [
            "The cohort contains only manually positive frames.",
            "The threshold and endpoint were examined on the development cohort.",
            "Unmatched candidates are unadjudicated and are not false positives.",
            "Candidate clusters are clusters of high-scoring window centers, not segmentation masks.",
        ],
    }
    write_json(output / "summary.json", summary)
    report = f"""# Raw-window-center operational development evaluation

This trial scans the complete radius-100 ROI without using manual locations
during detection. Every stride-5 window center with raw model score greater
than {args.threshold:g} is retained, and adjacent positive grid cells are
grouped with eight-connectivity. Manual locations are used only afterward for
evaluation.

| Endpoint | Result |
|---|---:|
| Evaluable manually positive frames | {frames_total} |
| Frames with a nearby raw score above threshold | {raw_local_positive_frames}/{frames_total} ({100 * raw_local_positive_frames / frames_total:.1f}%) |
| Frames with a one-to-one matched candidate cluster | {matched_frames}/{frames_total} ({100 * matched_frames / frames_total:.1f}%) |
| Eligible manual objects | {objects_total} |
| Manual objects with a nearby raw score | {raw_local_positive_objects}/{objects_total} ({100 * raw_local_positive_objects / objects_total:.1f}%) |
| One-to-one matched manual objects | {matched_objects}/{objects_total} ({100 * matched_objects / objects_total:.1f}%) |
| Candidate clusters | {candidates_total} |
| Matched candidate clusters | {len(matched_candidates)} |
| Unmatched candidate clusters | {unmatched_candidates} |
| Candidate match fraction | {100 * len(matched_candidates) / candidates_total:.1f}% |

The candidate match fraction is not precision. There are no independently
reviewed negative frames, and unmatched clusters have not been adjudicated.
Accuracy, precision, specificity, false-positive rate, and F1 are unavailable.

This is a development diagnostic, not an independently selected or tested
operating point. Candidate clusters represent connected groups of high-scoring
window centers rather than pixel-level segmentation masks.
"""
    (output / "report.md").write_text(report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
