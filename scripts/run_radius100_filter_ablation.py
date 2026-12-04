#!/usr/bin/env python3
"""Locked one-rule-at-a-time postprocessing ablation for radius-100 validation."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if not total:
        return [math.nan, math.nan]
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-outcomes", type=Path, required=True)
    parser.add_argument("--overlay-manifest", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--radius", type=float, default=100)
    parser.add_argument("--center-x", type=float, default=212.5)
    parser.add_argument("--center-y", type=float, default=203.5)
    parser.add_argument("--minimum-area", type=int, default=100)
    parser.add_argument("--maximum-eccentricity", type=float, default=0.95)
    parser.add_argument("--patch-size", type=int, default=41)
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()

    import numpy as np
    from scipy.ndimage import binary_dilation
    from scipy.optimize import linear_sum_assignment
    from skimage.measure import label, regionprops
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ripple_rebuttal.manual_validation import smooth_hamming
    from scripts.infer_timediff_contours import valid_model_support

    manual = read_csv(args.manual_outcomes)
    frame_manifest = {row["frame_id"]: row for row in read_csv(args.overlay_manifest)}
    detection_rows = read_csv(args.detections)
    encoded = json.loads(detection_rows[0]["mask_rle"])
    height, width = int(encoded["shape"][0]), int(encoded["shape"][1])
    valid_support, _, crop_bounds = valid_model_support((height, width), (height, width))
    support_edge = valid_support & binary_dilation(
        ~valid_support, structure=np.ones((3, 3), dtype=bool)
    )
    yy, xx = np.indices((height, width))
    roi = (xx - args.center_x) ** 2 + (yy - args.center_y) ** 2 <= args.radius**2

    by_manual: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manual:
        by_manual[row["frame_id"]].append(row)
    frame_ids = sorted(by_manual)
    score_maps = {}
    base_regions: dict[str, list[dict[str, Any]]] = {}
    half = args.patch_size // 2
    for frame_id in frame_ids:
        with np.load(frame_manifest[frame_id]["score_cache_path"]) as stored:
            grid = stored["score_grid"]
        full = smooth_hamming(grid, height, width, args.patch_size, args.stride)
        score_maps[frame_id] = full
        labels = label(full > args.threshold, connectivity=2)
        regions = []
        for region in regionprops(labels, intensity_image=full):
            regions.append({
                "mask": labels == region.label,
                "area": int(region.area),
                "eccentricity": float(region.eccentricity),
            })
        base_regions[frame_id] = regions

    configurations = [
        {
            "configuration": "baseline",
            "changed_rule": "none",
            "minimum_area": args.minimum_area,
            "maximum_eccentricity": args.maximum_eccentricity,
            "roi_handling": "reject_complete_component_if_any_pixel_outside",
            "support_handling": "reject_complete_component_if_outside_or_touching_edge",
        },
        {
            "configuration": "no_minimum_area_filter",
            "changed_rule": "minimum area: >=100 to disabled",
            "minimum_area": 1,
            "maximum_eccentricity": args.maximum_eccentricity,
            "roi_handling": "reject_complete_component_if_any_pixel_outside",
            "support_handling": "reject_complete_component_if_outside_or_touching_edge",
        },
        {
            "configuration": "no_eccentricity_filter",
            "changed_rule": "maximum eccentricity: <=0.95 to disabled",
            "minimum_area": args.minimum_area,
            "maximum_eccentricity": None,
            "roi_handling": "reject_complete_component_if_any_pixel_outside",
            "support_handling": "reject_complete_component_if_outside_or_touching_edge",
        },
        {
            "configuration": "clip_at_radius100",
            "changed_rule": "radius handling: complete-component rejection to clipping",
            "minimum_area": args.minimum_area,
            "maximum_eccentricity": args.maximum_eccentricity,
            "roi_handling": "clip_component_to_roi_after_locked_morphology_filters",
            "support_handling": "reject_complete_component_if_outside_or_touching_edge",
        },
        {
            "configuration": "clip_at_valid_image_support",
            "changed_rule": "support handling: complete-component rejection to clipping",
            "minimum_area": args.minimum_area,
            "maximum_eccentricity": args.maximum_eccentricity,
            "roi_handling": "reject_complete_component_if_any_pixel_outside",
            "support_handling": "clip_component_to_valid_support_after_locked_morphology_filters",
        },
    ]

    summary_rows = []
    object_rows = []
    frame_rows = []
    for config in configurations:
        total_components = 0
        total_pairs = 0
        total_direct_overlap = 0
        positive_frames = 0
        for frame_id in frame_ids:
            retained = []
            for region in base_regions[frame_id]:
                mask = region["mask"]
                if region["area"] < config["minimum_area"]:
                    continue
                maximum_eccentricity = config["maximum_eccentricity"]
                if maximum_eccentricity is not None and region["eccentricity"] > maximum_eccentricity:
                    continue

                working = mask
                if config["support_handling"].startswith("reject"):
                    if np.any(working & ~valid_support) or np.any(working & support_edge):
                        continue
                else:
                    working = working & valid_support
                    if not np.any(working):
                        continue

                if config["roi_handling"].startswith("reject"):
                    if np.any(working & ~roi):
                        continue
                else:
                    working = working & roi
                    if not np.any(working):
                        continue
                retained.append(working)

            marks = by_manual[frame_id]
            overlap = np.zeros((len(marks), len(retained)), dtype=int)
            for manual_index, mark in enumerate(marks):
                x = int(round(float(mark["centroid_x"])))
                y = int(round(float(mark["centroid_y"])))
                xmin, xmax = x - half, x + half
                ymin, ymax = y - half, y + half
                for model_index, mask in enumerate(retained):
                    overlap[manual_index, model_index] = int(
                        mask[ymin : ymax + 1, xmin : xmax + 1].sum()
                    )
            pairs = []
            if overlap.size:
                reward = np.where(overlap > 0, 1_000_000 + overlap, 0)
                manual_indices, model_indices = linear_sum_assignment(reward, maximize=True)
                pairs = [
                    (int(i), int(j)) for i, j in zip(manual_indices, model_indices)
                    if overlap[i, j] > 0
                ]
            matched_manual = {i for i, _ in pairs}
            directly_overlapped = set(np.flatnonzero(np.any(overlap > 0, axis=1))) if overlap.size else set()
            total_components += len(retained)
            total_pairs += len(pairs)
            total_direct_overlap += len(directly_overlapped)
            positive_frames += bool(pairs)
            frame_rows.append({
                "configuration": config["configuration"],
                "frame_id": frame_id,
                "manual_objects": len(marks),
                "retained_components": len(retained),
                "directly_overlapped_manual_objects": len(directly_overlapped),
                "one_to_one_pairs": len(pairs),
                "frame_recovered": bool(pairs),
            })
            for index, mark in enumerate(marks):
                object_rows.append({
                    "configuration": config["configuration"],
                    "frame_id": frame_id,
                    "manual_annotation_id": mark["manual_annotation_id"],
                    "direct_component_overlap": index in directly_overlapped,
                    "one_to_one_matched": index in matched_manual,
                })

        frame_ci = wilson(positive_frames, len(frame_ids))
        object_ci = wilson(total_pairs, len(manual))
        summary_rows.append({
            **config,
            "evaluated_frames": len(frame_ids),
            "eligible_manual_objects": len(manual),
            "retained_components": total_components,
            "frames_recovered": positive_frames,
            "frame_recovery_percent": 100 * positive_frames / len(frame_ids),
            "frame_recovery_wilson95_low_percent": 100 * frame_ci[0],
            "frame_recovery_wilson95_high_percent": 100 * frame_ci[1],
            "directly_overlapped_manual_objects": total_direct_overlap,
            "direct_object_overlap_percent": 100 * total_direct_overlap / len(manual),
            "one_to_one_true_positive_pairs": total_pairs,
            "one_to_one_false_negative_objects": len(manual) - total_pairs,
            "one_to_one_object_recall_percent": 100 * total_pairs / len(manual),
            "object_recall_wilson95_low_percent": 100 * object_ci[0],
            "object_recall_wilson95_high_percent": 100 * object_ci[1],
            "unmatched_component_candidates": total_components - total_pairs,
            "closed_world_precision_percent_if_manual_catalog_exhaustive":
                100 * total_pairs / total_components if total_components else math.nan,
        })

    baseline = summary_rows[0]
    for row in summary_rows:
        row["delta_frame_recovery_percentage_points"] = (
            row["frame_recovery_percent"] - baseline["frame_recovery_percent"]
        )
        row["delta_object_recall_percentage_points"] = (
            row["one_to_one_object_recall_percent"]
            - baseline["one_to_one_object_recall_percent"]
        )
        row["delta_retained_components"] = (
            row["retained_components"] - baseline["retained_components"]
        )
        row["delta_unmatched_component_candidates"] = (
            row["unmatched_component_candidates"]
            - baseline["unmatched_component_candidates"]
        )

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "filter_ablation_summary.csv", summary_rows)
    write_csv(output / "filter_ablation_frame_outcomes.csv", frame_rows)
    write_csv(output / "filter_ablation_manual_object_outcomes.csv", object_rows)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE_LOCKED_ONE_RULE_AT_A_TIME_FILTER_ABLATION",
        "score_threshold": args.threshold,
        "score_maps": "cached explicit adjacent-frame differences; CNN scores unchanged",
        "roi": {
            "radius_pixels": args.radius,
            "center_xy": [args.center_x, args.center_y],
        },
        "baseline": {
            "minimum_area": args.minimum_area,
            "maximum_eccentricity": args.maximum_eccentricity,
            "crop_bounds_xmin_xmax_ymin_ymax": list(crop_bounds),
        },
        "design": "one rule changed at a time relative to baseline; morphology for clipping variants is measured before clipping",
        "inputs": {
            "manual_outcomes": str(args.manual_outcomes.resolve()),
            "overlay_manifest": str(args.overlay_manifest.resolve()),
            "detections": str(args.detections.resolve()),
        },
        "results": summary_rows,
        "limitations": [
            "This is a sensitivity analysis on the same manual-positive cohort, not an independent test.",
            "Unmatched components are unadjudicated candidates, not confirmed false positives.",
            "Specificity and false-positive rate are not identifiable without manually negative frames.",
            "The support-clipping contrast is conditional on the radius-100 rule, whose central ROI is nested well inside image support.",
        ],
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [row["configuration"].replace("_", "\n") for row in summary_rows]
    x = np.arange(len(summary_rows))
    fig, axes = plt.subplots(2, 1, figsize=(9, 8.5), constrained_layout=True)
    axes[0].bar(x - 0.18, [row["frame_recovery_percent"] for row in summary_rows],
                width=0.36, label="frame recovery")
    axes[0].bar(x + 0.18, [row["one_to_one_object_recall_percent"] for row in summary_rows],
                width=0.36, label="one-to-one object recall")
    axes[0].set_ylabel("Recovery (%)")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 100)
    axes[0].legend()
    axes[0].set_title("Locked radius-100 postprocessing sensitivity, score > 0.95")
    axes[1].bar(x - 0.18, [row["retained_components"] for row in summary_rows],
                width=0.36, label="retained components")
    axes[1].bar(x + 0.18, [row["unmatched_component_candidates"] for row in summary_rows],
                width=0.36, label="unmatched candidates")
    axes[1].set_ylabel("Count")
    axes[1].set_xticks(x, labels)
    axes[1].legend()
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"filter_ablation_summary.{suffix}", dpi=200)
    plt.close(fig)

    readme = [
        "# Radius-100 filter ablation",
        "",
        "The CNN score maps are fixed explicit time-difference predictions at score > 0.95. "
        "Each variant changes one postprocessing rule relative to the baseline.",
        "",
        "| Configuration | Frame recovery | One-to-one object recall | Retained components | Unmatched candidates |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        readme.append(
            f"| {row['configuration']} | {row['frame_recovery_percent']:.1f}% "
            f"({row['frames_recovered']}/{row['evaluated_frames']}) | "
            f"{row['one_to_one_object_recall_percent']:.1f}% "
            f"({row['one_to_one_true_positive_pairs']}/{row['eligible_manual_objects']}) | "
            f"{row['retained_components']} | {row['unmatched_component_candidates']} |"
        )
    readme.extend([
        "",
        "Unmatched components are review candidates, not confirmed false positives. "
        "This same-cohort analysis identifies sensitivity to postprocessing choices but cannot "
        "select a final rule or estimate specificity without independent validation and negative frames.",
        "",
    ])
    (output / "README.md").write_text("\n".join(readme))
    print(json.dumps({"status": manifest["status"], "results": summary_rows}, indent=2))


if __name__ == "__main__":
    main()
