#!/usr/bin/env python3
"""Separate raw-window, smoothing/filtering, and assignment losses for manual objects."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def decode_rle(value: str):
    import numpy as np

    encoded = json.loads(value)
    mask = np.zeros(encoded["shape"][0] * encoded["shape"][1], dtype=bool)
    for start, length in encoded["runs"]:
        mask[int(start) : int(start) + int(length)] = True
    return mask.reshape(encoded["shape"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-outcomes", type=Path, required=True)
    parser.add_argument("--overlay-manifest", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--patch-size", type=int, default=41)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--radius", type=float, default=100)
    parser.add_argument("--center-x", type=float, default=212.5)
    parser.add_argument("--center-y", type=float, default=203.5)
    args = parser.parse_args()

    import numpy as np
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ripple_rebuttal.manual_validation import smooth_hamming

    manual = read_csv(args.manual_outcomes)
    frames = {row["frame_id"]: row for row in read_csv(args.overlay_manifest)}
    detection_rows = read_csv(args.detections)
    encoded_shape = json.loads(detection_rows[0]["mask_rle"])["shape"]
    height, width = int(encoded_shape[0]), int(encoded_shape[1])
    roi_y, roi_x = np.indices((height, width))
    roi = (
        (roi_x - args.center_x) ** 2 + (roi_y - args.center_y) ** 2
        <= args.radius**2
    )
    detections: dict[str, list[object]] = defaultdict(list)
    for row in detection_rows:
        mask = decode_rle(row["mask_rle"])
        if not bool(np.any(mask & ~roi)):
            detections[row["frame_id"]].append(mask)

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manual:
        grouped[row["frame_id"]].append(row)
    output_rows = []
    half = args.patch_size // 2
    for frame_id, marks in sorted(grouped.items()):
        frame = frames[frame_id]
        with np.load(frame["score_cache_path"]) as stored:
            grid = stored["score_grid"]
        full = smooth_hamming(grid, height, width, args.patch_size, args.stride)
        grid_y, grid_x = np.indices(grid.shape)
        center_x = grid_x * args.stride + half
        center_y = grid_y * args.stride + half
        for mark in marks:
            x = int(round(float(mark["centroid_x"])))
            y = int(round(float(mark["centroid_y"])))
            xmin, xmax = x - half, x + half
            ymin, ymax = y - half, y + half
            local_windows = (
                (center_x >= xmin) & (center_x <= xmax)
                & (center_y >= ymin) & (center_y <= ymax)
            )
            raw_max = float(grid[local_windows].max()) if np.any(local_windows) else float("nan")
            smooth_max = float(full[ymin : ymax + 1, xmin : xmax + 1].max())
            retained_overlap = any(
                bool(mask[ymin : ymax + 1, xmin : xmax + 1].any())
                for mask in detections.get(frame_id, [])
            )
            matched = mark["reference_outcome"] == "true_positive"
            raw_positive = raw_max > args.threshold
            smooth_positive = smooth_max > args.threshold
            if matched:
                stage = "matched_true_positive"
            elif not raw_positive:
                stage = "raw_local_score_below_threshold"
            elif not smooth_positive:
                stage = "lost_during_interpolation_smoothing"
            elif not retained_overlap:
                stage = "lost_during_component_or_roi_filtering"
            else:
                stage = "retained_overlap_but_unmatched_one_to_one_competition"
            output_rows.append({
                **mark,
                "raw_local_max_patch_score": raw_max,
                "raw_local_score_above_threshold": raw_positive,
                "smoothed_manual_support_max_score": smooth_max,
                "smoothed_support_above_threshold": smooth_positive,
                "any_retained_component_overlap": retained_overlap,
                "attrition_stage": stage,
            })

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "manual_object_stage_outcomes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    counts = Counter(row["attrition_stage"] for row in output_rows)
    by_frame: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in output_rows:
        by_frame[str(row["frame_id"])].append(row)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "threshold": args.threshold,
        "radius_pixels": args.radius,
        "roi_center_xy": [args.center_x, args.center_y],
        "manual_objects": len(output_rows),
        "stage_counts": dict(counts),
        "raw_local_positive_objects": sum(row["raw_local_score_above_threshold"] for row in output_rows),
        "smoothed_support_positive_objects": sum(row["smoothed_support_above_threshold"] for row in output_rows),
        "retained_component_overlap_objects": sum(row["any_retained_component_overlap"] for row in output_rows),
        "one_to_one_matched_objects": sum(row["reference_outcome"] == "true_positive" for row in output_rows),
        "frame_counts": {
            "evaluated_manual_positive_frames": len(by_frame),
            "any_raw_local_positive": sum(
                any(bool(row["raw_local_score_above_threshold"]) for row in rows)
                for rows in by_frame.values()
            ),
            "any_smoothed_support_positive": sum(
                any(bool(row["smoothed_support_above_threshold"]) for row in rows)
                for rows in by_frame.values()
            ),
            "any_retained_component_overlap": sum(
                any(bool(row["any_retained_component_overlap"]) for row in rows)
                for rows in by_frame.values()
            ),
            "one_to_one_spatially_matched": sum(
                any(row["reference_outcome"] == "true_positive" for row in rows)
                for rows in by_frame.values()
            ),
        },
        "definitions": {
            "raw_local_positive": "at least one stride-5 raw 41x41 window whose center lies in the manual 41x41 support has score > threshold",
            "smoothed_support_positive": "the interpolated/Hamming-smoothed score exceeds threshold at any pixel in the manual support",
            "retained_overlap": "a postprocessed component surviving area, eccentricity, boundary, and circular-ROI rules intersects the manual support",
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "README.md").write_text(
        "# Full-frame recognition attrition\n\n"
        f"At threshold {args.threshold:g}, {summary['raw_local_positive_objects']}/{len(output_rows)} "
        f"manual objects have a positive nearby raw sliding window, "
        f"{summary['smoothed_support_positive_objects']}/{len(output_rows)} remain positive after "
        f"score interpolation/smoothing, {summary['retained_component_overlap_objects']}/{len(output_rows)} "
        f"overlap a retained postprocessed component, and {summary['one_to_one_matched_objects']}/"
        f"{len(output_rows)} receive a one-to-one match.\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
