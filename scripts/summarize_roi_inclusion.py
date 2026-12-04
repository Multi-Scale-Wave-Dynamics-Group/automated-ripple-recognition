#!/usr/bin/env python3
"""Partition full-support manual objects and model components by circular ROI relation."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-annotations", type=Path, required=True)
    parser.add_argument("--manual-outcomes", type=Path, required=True)
    parser.add_argument("--model-detections", type=Path, required=True)
    parser.add_argument("--model-outcomes", type=Path, required=True)
    parser.add_argument("--canonical-summary", type=Path, required=True)
    parser.add_argument("--full-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=100.0)
    parser.add_argument("--center-x", type=float, default=212.5)
    parser.add_argument("--center-y", type=float, default=203.5)
    parser.add_argument("--manual-half-size", type=int, default=20)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def decode_rle(value: str):
    import numpy as np

    encoded = json.loads(value)
    flat = np.zeros(int(np.prod(encoded["shape"])), dtype=bool)
    for start, length in encoded["runs"]:
        flat[int(start) : int(start) + int(length)] = True
    return flat.reshape(encoded["shape"])


def main() -> None:
    args = parse_args()
    import numpy as np

    manual_annotations = {
        row["manual_annotation_id"]: row for row in read_csv(args.manual_annotations)
    }
    manual_outcomes = read_csv(args.manual_outcomes)
    detections = {
        row["frame_detection_id"]: row for row in read_csv(args.model_detections)
    }
    model_outcomes = read_csv(args.model_outcomes)
    first_detection = next(iter(detections.values()))
    shape = tuple(json.loads(first_detection["mask_rle"])["shape"])
    yy, xx = np.indices(shape)
    roi = (
        (xx - args.center_x) ** 2 + (yy - args.center_y) ** 2
        <= args.radius**2
    )

    manual_rows = []
    for outcome in manual_outcomes:
        annotation = manual_annotations[outcome["manual_annotation_id"]]
        x = int(round(float(annotation["centroid_x"])))
        y = int(round(float(annotation["centroid_y"])))
        xmin, xmax = x - args.manual_half_size, x + args.manual_half_size
        ymin, ymax = y - args.manual_half_size, y + args.manual_half_size
        support_roi = roi[ymin : ymax + 1, xmin : xmax + 1]
        relation = (
            "fully_inside"
            if bool(np.all(support_roi))
            else "fully_outside"
            if not bool(np.any(support_roi))
            else "crosses_boundary"
        )
        manual_rows.append(
            {
                "manual_annotation_id": outcome["manual_annotation_id"],
                "frame_id": outcome["frame_id"],
                "roi_relation": relation,
                "one_to_one_matched": outcome["reference_outcome"] == "true_positive",
                "matched_frame_detection_id": outcome["matched_frame_detection_id"],
            }
        )

    model_rows = []
    for outcome in model_outcomes:
        detection = detections[outcome["frame_detection_id"]]
        mask = decode_rle(detection["mask_rle"])
        relation = (
            "fully_inside"
            if not bool(np.any(mask & ~roi))
            else "fully_outside"
            if not bool(np.any(mask & roi))
            else "crosses_boundary"
        )
        model_rows.append(
            {
                "frame_detection_id": outcome["frame_detection_id"],
                "frame_id": outcome["frame_id"],
                "roi_relation": relation,
                "one_to_one_matched": outcome["reference_outcome"] == "true_positive",
                "matched_manual_annotation_id": outcome[
                    "matched_manual_annotation_id"
                ],
                "preclip_area_pixels": detection.get(
                    "preclip_area_pixels", detection["area_pixels"]
                ),
            }
        )

    def aggregate(rows: list[dict[str, Any]], unit: str) -> list[dict[str, Any]]:
        result = []
        for relation in ("fully_inside", "crosses_boundary", "fully_outside"):
            subset = [row for row in rows if row["roi_relation"] == relation]
            matched = sum(bool(row["one_to_one_matched"]) for row in subset)
            result.append(
                {
                    "unit": unit,
                    "roi_relation": relation,
                    "total": len(subset),
                    "one_to_one_matched": matched,
                    "unmatched": len(subset) - matched,
                    "match_fraction_percent": (
                        100 * matched / len(subset) if subset else None
                    ),
                }
            )
        return result

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "manual_objects_by_roi_relation.csv", manual_rows)
    write_csv(output / "model_components_by_roi_relation.csv", model_rows)
    relation_summary = aggregate(manual_rows, "manual_object") + aggregate(
        model_rows, "model_component"
    )
    write_csv(output / "roi_relation_summary.csv", relation_summary)

    canonical = json.loads(args.canonical_summary.read_text())
    full = json.loads(args.full_summary.read_text())
    summary = {
        "status": "COMPLETE_ROI_INCLUSION_COMPARISON",
        "roi": {
            "radius_pixels": args.radius,
            "center_xy": [args.center_x, args.center_y],
        },
        "canonical_radius100_clipped": {
            "evaluated_frames": canonical["evaluated_manual_positive_frames"],
            "eligible_manual_objects": canonical["eligible_manual_objects"],
            "eligible_model_components": canonical["eligible_model_objects"],
            "one_to_one_matches": canonical["one_to_one_true_positive_pairs"],
            "manual_object_recall_percent": canonical["object_recall_percent"],
            "unmatched_model_candidates": canonical[
                "unadjudicated_model_fp_candidates"
            ],
        },
        "full_admissible_support": {
            "evaluated_frames": full["evaluated_manual_positive_frames"],
            "eligible_manual_objects": full["eligible_manual_objects"],
            "eligible_model_components": full["eligible_model_objects"],
            "one_to_one_matches": full["one_to_one_true_positive_pairs"],
            "manual_object_recall_percent": full["object_recall_percent"],
            "unmatched_model_candidates": full[
                "unadjudicated_model_fp_candidates"
            ],
        },
        "relation_summary": relation_summary,
        "interpretation_limits": [
            "Radius-100 and full-support results use different manual-object and frame denominators and are not interchangeable.",
            "Unmatched model components are unadjudicated candidates, not confirmed false positives.",
            "The full-support cohort remains manual-positive only; specificity and false-positive rate are unavailable.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
