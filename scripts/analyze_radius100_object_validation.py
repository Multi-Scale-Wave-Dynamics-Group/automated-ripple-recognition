#!/usr/bin/env python3
"""Primary radius-100 frame/object validation with one-to-one spatial matching."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_rle(value: str):
    import numpy as np

    encoded = json.loads(value)
    shape = tuple(int(item) for item in encoded["shape"])
    flat = np.zeros(shape[0] * shape[1], dtype=bool)
    for start, length in encoded["runs"]:
        flat[int(start) : int(start) + int(length)] = True
    return flat.reshape(shape)


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return math.nan, math.nan
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def pct(value: int, total: int) -> float:
    return 100 * value / total if total else math.nan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-annotations", type=Path, required=True)
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--model-detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=int, default=100)
    parser.add_argument("--center-x", type=float, default=212.5)
    parser.add_argument("--center-y", type=float, default=203.5)
    parser.add_argument("--manual-half-size", type=int, default=20)
    parser.add_argument("--score-threshold", type=float)
    parser.add_argument(
        "--disable-roi",
        action="store_true",
        help="Use the full admissible image support instead of a circular ROI.",
    )
    args = parser.parse_args()

    import numpy as np
    from scipy.optimize import linear_sum_assignment

    manual = read_csv(args.manual_annotations)
    frames = read_csv(args.frame_manifest)
    detections = read_csv(args.model_detections)
    frame_lookup = {row["frame_id"]: row for row in frames}
    by_manual: dict[str, list[tuple[dict[str, str], tuple[int, int, int, int]]]] = defaultdict(list)
    by_model: dict[str, list[tuple[dict[str, str], Any]]] = defaultdict(list)
    height = int(detections[0]["image_height"])
    width = int(detections[0]["image_width"])
    yy, xx = np.indices((height, width))
    roi = (
        np.ones((height, width), dtype=bool)
        if args.disable_roi
        else (xx - args.center_x) ** 2 + (yy - args.center_y) ** 2 <= args.radius**2
    )

    for row in manual:
        x = int(round(float(row["centroid_x"])))
        y = int(round(float(row["centroid_y"])))
        box = (x - args.manual_half_size, x + args.manual_half_size,
               y - args.manual_half_size, y + args.manual_half_size)
        xmin, xmax, ymin, ymax = box
        inside = (
            0 <= xmin <= xmax < width and 0 <= ymin <= ymax < height
            and all(bool(roi[corner_y, corner_x]) for corner_x in (xmin, xmax) for corner_y in (ymin, ymax))
        )
        if inside:
            by_manual[row["frame_id"]].append((row, box))
    for row in detections:
        mask = decode_rle(row["mask_rle"])
        if not bool(np.any(mask & ~roi)):
            by_model[row["frame_id"]].append((row, mask))

    pair_rows: list[dict[str, Any]] = []
    manual_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    candidate_review_rows: list[dict[str, Any]] = []

    for frame_id in sorted(by_manual):
        frame = frame_lookup[frame_id]
        marks = by_manual[frame_id]
        models = by_model.get(frame_id, [])
        available = frame["inference_status"].startswith("created")
        if not available:
            frame_rows.append(
                {
                    "frame_id": frame_id,
                    "timestamp": frame["timestamp"],
                    "observing_night": frame["observing_night"],
                    "inference_available": False,
                    "eligible_manual_objects": len(marks),
                    "eligible_model_objects": 0,
                    "one_to_one_true_positive_pairs": "",
                    "false_negative_manual_objects": "",
                    "unmatched_model_fp_candidates": "",
                    "frame_spatial_outcome": "unavailable",
                    "reason": frame["exclusion_reason"],
                }
            )
            continue

        overlap = np.zeros((len(marks), len(models)), dtype=int)
        for manual_index, (_, (xmin, xmax, ymin, ymax)) in enumerate(marks):
            for model_index, (_, mask) in enumerate(models):
                overlap[manual_index, model_index] = int(mask[ymin : ymax + 1, xmin : xmax + 1].sum())
        pairs: list[tuple[int, int]] = []
        if overlap.size:
            # The large constant prioritizes maximum match cardinality; pixel
            # overlap then selects the spatially strongest assignment.
            reward = np.where(overlap > 0, 1_000_000 + overlap, 0)
            manual_indices, model_indices = linear_sum_assignment(reward, maximize=True)
            pairs = [
                (int(i), int(j)) for i, j in zip(manual_indices, model_indices) if overlap[i, j] > 0
            ]
        matched_manual = {i for i, _ in pairs}
        matched_model = {j for _, j in pairs}

        for manual_index, (model_index) in pairs:
            mark, _ = marks[manual_index]
            model, _ = models[model_index]
            distance = math.hypot(
                float(mark["centroid_x"]) - float(model["centroid_x"]),
                float(mark["centroid_y"]) - float(model["centroid_y"]),
            )
            pair_rows.append(
                {
                    "frame_id": frame_id,
                    "timestamp": frame["timestamp"],
                    "manual_annotation_id": mark["manual_annotation_id"],
                    "frame_detection_id": model["frame_detection_id"],
                    "support_overlap_pixels": int(overlap[manual_index, model_index]),
                    "centroid_distance_pixels": distance,
                    "outcome": "true_positive_pair",
                    "matching_rule": "maximum-cardinality one-to-one assignment among positive mask/support overlaps; overlap breaks ties",
                }
            )

        for index, (mark, _) in enumerate(marks):
            matched = index in matched_manual
            match = next((models[j][0]["frame_detection_id"] for i, j in pairs if i == index), "")
            manual_rows.append(
                {
                    "frame_id": frame_id,
                    "timestamp": frame["timestamp"],
                    "manual_annotation_id": mark["manual_annotation_id"],
                    "centroid_x": mark["centroid_x"],
                    "centroid_y": mark["centroid_y"],
                    "matched_frame_detection_id": match,
                    "reference_outcome": "true_positive" if matched else "false_negative",
                }
            )
        for index, (model, _) in enumerate(models):
            matched = index in matched_model
            match = next((marks[i][0]["manual_annotation_id"] for i, j in pairs if j == index), "")
            candidate_prefix = "FULL_" if args.disable_roi else f"R{args.radius}_"
            candidate_id = candidate_prefix + hashlib.sha256(
                model["frame_detection_id"].encode()
            ).hexdigest()[:10].upper()
            model_rows.append(
                {
                    "candidate_id": candidate_id,
                    "frame_id": frame_id,
                    "timestamp": frame["timestamp"],
                    "frame_detection_id": model["frame_detection_id"],
                    "centroid_x": model["centroid_x"],
                    "centroid_y": model["centroid_y"],
                    "matched_manual_annotation_id": match,
                    "reference_outcome": "true_positive" if matched else "unadjudicated_fp_candidate",
                    "closed_world_outcome_if_manual_catalog_exhaustive": "true_positive" if matched else "false_positive",
                }
            )
            if not matched:
                candidate_review_rows.append(
                    {
                        "candidate_id": candidate_id,
                        "frame_id": frame_id,
                        "timestamp": frame["timestamp"],
                        "frame_detection_id": model["frame_detection_id"],
                        "centroid_x": model["centroid_x"],
                        "centroid_y": model["centroid_y"],
                        "frame_overlay_path": frame["overlay_path"],
                        "review_label_ripple_non_ripple_ambiguous": "",
                        "confidence_high_medium_low": "",
                        "artifact_category": "",
                        "notes": "",
                    }
                )
        frame_rows.append(
            {
                "frame_id": frame_id,
                "timestamp": frame["timestamp"],
                "observing_night": frame["observing_night"],
                "inference_available": True,
                "eligible_manual_objects": len(marks),
                "eligible_model_objects": len(models),
                "one_to_one_true_positive_pairs": len(pairs),
                "false_negative_manual_objects": len(marks) - len(pairs),
                "unmatched_model_fp_candidates": len(models) - len(pairs),
                "frame_spatial_outcome": "true_positive" if pairs else "false_negative",
                "reason": "",
            }
        )

    evaluated_frames = [row for row in frame_rows if row["inference_available"]]
    unavailable_frames = [row for row in frame_rows if not row["inference_available"]]
    tp_pairs = len(pair_rows)
    manual_total = len(manual_rows)
    model_total = len(model_rows)
    false_negatives = sum(row["reference_outcome"] == "false_negative" for row in manual_rows)
    fp_candidates = sum(row["reference_outcome"] == "unadjudicated_fp_candidate" for row in model_rows)
    spatial_tp_frames = sum(row["frame_spatial_outcome"] == "true_positive" for row in evaluated_frames)
    frame_low, frame_high = wilson(spatial_tp_frames, len(evaluated_frames))
    recall_low, recall_high = wilson(tp_pairs, manual_total)
    candidate_precision = tp_pairs / model_total if model_total else math.nan
    recall = tp_pairs / manual_total if manual_total else math.nan
    conditional_f1 = 2 * candidate_precision * recall / (candidate_precision + recall)
    summary = {
        "status": (
            "COMPLETE_FULL_SUPPORT_ONE_TO_ONE_OBJECT_VALIDATION"
            if args.disable_roi
            else "COMPLETE_PRIMARY_RADIUS100_ONE_TO_ONE_OBJECT_VALIDATION"
        ),
        "score_threshold": args.score_threshold,
        "evaluation_scope": (
            "full_admissible_image_support"
            if args.disable_roi
            else "circular_roi"
        ),
        "radius_pixels": None if args.disable_roi else args.radius,
        "roi_center_xy": None if args.disable_roi else [args.center_x, args.center_y],
        "manual_positive_frames_in_roi": len(frame_rows),
        "evaluated_manual_positive_frames": len(evaluated_frames),
        "unavailable_manual_positive_frames": len(unavailable_frames),
        "frame_spatial_true_positives": spatial_tp_frames,
        "frame_spatial_false_negatives": len(evaluated_frames) - spatial_tp_frames,
        "frame_spatial_sensitivity_percent": pct(spatial_tp_frames, len(evaluated_frames)),
        "frame_spatial_sensitivity_wilson95_percent": [100 * frame_low, 100 * frame_high],
        "eligible_manual_objects": manual_total,
        "eligible_model_objects": model_total,
        "one_to_one_true_positive_pairs": tp_pairs,
        "false_negative_manual_objects": false_negatives,
        "unadjudicated_model_fp_candidates": fp_candidates,
        "object_recall_percent": 100 * recall,
        "object_recall_wilson95_percent": [100 * recall_low, 100 * recall_high],
        "closed_world_precision_percent_if_manual_catalog_exhaustive": 100 * candidate_precision,
        "closed_world_f1_percent_if_manual_catalog_exhaustive": 100 * conditional_f1,
        "true_negatives": None,
        "specificity": None,
        "false_positive_rate": None,
        "interpretation": {
            "true_positive": "one eligible model component assigned to one eligible manual 41x41 support by positive spatial overlap",
            "false_negative": "eligible manual ripple support with no assigned overlapping model component",
            "fp_candidate": "eligible model component with no assigned manual support; not a confirmed false positive without exhaustive reference labels or adjudication",
            "frame_level_limit": "all evaluated frames are manual-positive, so frame-level FP, TN, specificity, and FPR are not identifiable",
        },
    }

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "one_to_one_true_positive_pairs.csv", pair_rows)
    write_csv(output / "manual_object_outcomes.csv", manual_rows)
    write_csv(output / "model_object_outcomes.csv", model_rows)
    write_csv(output / "frame_level_outcomes.csv", frame_rows)
    write_csv(output / "unmatched_model_candidate_review_form.csv", candidate_review_rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **summary,
        "inputs": {
            "manual_annotations": {"path": str(args.manual_annotations.resolve()), "sha256": sha256(args.manual_annotations)},
            "frame_manifest": {"path": str(args.frame_manifest.resolve()), "sha256": sha256(args.frame_manifest)},
            "model_detections": {"path": str(args.model_detections.resolve()), "sha256": sha256(args.model_detections)},
        },
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    threshold_description = (
        f" The model score threshold is {args.score_threshold:g}."
        if args.score_threshold is not None else ""
    )
    scope_description = (
        "The evaluation uses the full admissible image support; no circular ROI "
        "filter is applied to manual supports or model components."
        if args.disable_roi
        else (
            f"The primary ROI is a radius-{args.radius} pixel circle centered at "
            f"({args.center_x}, {args.center_y}). Complete manual 41x41 supports "
            "and complete model-component masks must lie inside the ROI."
        )
    )
    text = f"""# {"Full-support" if args.disable_roi else "Primary radius-100"} validation

{scope_description}{threshold_description}

## Frame-level spatial sensitivity

- Evaluable manual-positive frames: {len(evaluated_frames)}
- Spatial TP frames: {spatial_tp_frames}
- Spatial FN frames: {len(evaluated_frames) - spatial_tp_frames}
- Sensitivity: {pct(spatial_tp_frames, len(evaluated_frames)):.1f}% (Wilson 95% CI {100*frame_low:.1f}--{100*frame_high:.1f}%)
- Unavailable frames excluded from the denominator: {len(unavailable_frames)}

## One-to-one object accounting

- Eligible manual ripple objects: {manual_total}
- Eligible model components: {model_total}
- TP pairs: {tp_pairs}
- FN manual objects: {false_negatives}
- Unmatched model FP candidates: {fp_candidates}
- Object recall: {100*recall:.1f}% (Wilson 95% CI {100*recall_low:.1f}--{100*recall_high:.1f}%)

If, and only if, the manual catalog is exhaustive, the {fp_candidates} unmatched candidates may be counted as false positives, giving conditional precision {100*candidate_precision:.1f}% and F1 {100*conditional_f1:.1f}%. Otherwise they require independent morphology review using `unmatched_model_candidate_review_form.csv`.

Frame-level specificity and false-positive rate cannot be computed because the cohort contains no manually negative frames.
"""
    (output / "README.md").write_text(text)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
