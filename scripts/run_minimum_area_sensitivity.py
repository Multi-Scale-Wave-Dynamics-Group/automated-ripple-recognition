#!/usr/bin/env python3
"""One-factor sensitivity analysis for the canonical minimum component area."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-objects", type=Path, required=True)
    parser.add_argument("--overlay-manifest", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--area-values",
        type=int,
        nargs="+",
        default=[1, 25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 750, 1000, 1500, 2000],
    )
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--maximum-eccentricity", type=float, default=0.95)
    parser.add_argument("--radius", type=float, default=100.0)
    parser.add_argument("--center-x", type=float, default=212.5)
    parser.add_argument("--center-y", type=float, default=203.5)
    parser.add_argument("--patch-size", type=int, default=41)
    parser.add_argument("--stride", type=int, default=5)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return math.nan, math.nan
    estimate = successes / total
    denominator = 1 + z * z / total
    center = (estimate + z * z / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            estimate * (1 - estimate) / total + z * z / (4 * total * total)
        )
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def component_id(frame_id: str, region_label: int) -> str:
    suffix = hashlib.sha256(f"{frame_id}|threshold-component|{region_label}".encode()).hexdigest()[:12]
    return f"component_{suffix}"


def main() -> None:
    args = parse_args()
    areas = sorted(set(args.area_values))
    if not areas or areas[0] < 1:
        raise ValueError("all --area-values must be positive integers")
    if 100 not in areas:
        raise ValueError("--area-values must include 100 for canonical reproduction")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.ndimage import binary_dilation
    from scipy.optimize import linear_sum_assignment
    from skimage.measure import label, regionprops

    from ripple_rebuttal.manual_validation import smooth_hamming
    from scripts.infer_timediff_contours import valid_model_support

    manual_rows = read_csv(args.manual_objects)
    overlay_rows = read_csv(args.overlay_manifest)
    overlay_by_frame = {row["frame_id"]: row for row in overlay_rows}
    detection_rows = read_csv(args.detections)
    if not detection_rows:
        raise ValueError("detection catalog is empty")
    encoded_shape = json.loads(detection_rows[0]["mask_rle"])["shape"]
    height, width = int(encoded_shape[0]), int(encoded_shape[1])
    valid_support, _, crop_bounds = valid_model_support(
        (height, width), (height, width)
    )
    support_edge = valid_support & binary_dilation(
        ~valid_support, structure=np.ones((3, 3), dtype=bool)
    )
    yy, xx = np.indices((height, width))
    roi = (
        (xx - args.center_x) ** 2 + (yy - args.center_y) ** 2
        <= args.radius**2
    )

    manual_by_frame: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manual_rows:
        manual_by_frame[row["frame_id"]].append(row)
    frame_ids = sorted(manual_by_frame)
    missing = [
        frame_id
        for frame_id in frame_ids
        if frame_id not in overlay_by_frame
        or not overlay_by_frame[frame_id]["inference_status"].startswith("created")
        or not Path(overlay_by_frame[frame_id]["score_cache_path"]).is_file()
    ]
    if missing:
        raise ValueError(f"{len(missing)} eligible-manual frames lack cached inference")

    base_regions: dict[str, list[dict[str, Any]]] = {}
    for frame_number, frame_id in enumerate(frame_ids, 1):
        with np.load(overlay_by_frame[frame_id]["score_cache_path"]) as stored:
            grid = stored["score_grid"]
        full_score = smooth_hamming(
            grid, height, width, args.patch_size, args.stride
        )
        labels = label(full_score > args.threshold, connectivity=2)
        regions = []
        for region in regionprops(labels, intensity_image=full_score):
            mask = labels == region.label
            if region.eccentricity > args.maximum_eccentricity:
                continue
            if np.any(mask & ~valid_support) or np.any(mask & support_edge):
                continue
            clipped = mask & roi
            if not np.any(clipped):
                continue
            regions.append(
                {
                    "component_id": component_id(frame_id, int(region.label)),
                    "label": int(region.label),
                    "mask": clipped,
                    "preclip_area": int(region.area),
                    "postclip_area": int(clipped.sum()),
                    "preclip_eccentricity": float(region.eccentricity),
                    "maximum_score": float(full_score[mask].max()),
                }
            )
        base_regions[frame_id] = regions
        if frame_number % 50 == 0 or frame_number == len(frame_ids):
            print(f"prepared threshold components for {frame_number}/{len(frame_ids)} frames", flush=True)

    half = args.patch_size // 2
    summary_rows: list[dict[str, Any]] = []
    frame_outcomes: list[dict[str, Any]] = []
    manual_outcomes: list[dict[str, Any]] = []
    component_outcomes: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []
    canonical_matches: set[str] = set()

    for minimum_area in areas:
        matched_frames = 0
        total_matches = 0
        total_components = 0
        matched_manual_ids: set[str] = set()
        for frame_id in frame_ids:
            marks = manual_by_frame[frame_id]
            components = [
                region
                for region in base_regions[frame_id]
                if region["preclip_area"] >= minimum_area
            ]
            overlap = np.zeros((len(marks), len(components)), dtype=int)
            for manual_index, mark in enumerate(marks):
                x = int(round(float(mark["centroid_x"])))
                y = int(round(float(mark["centroid_y"])))
                xmin, xmax = x - half, x + half
                ymin, ymax = y - half, y + half
                for model_index, component in enumerate(components):
                    overlap[manual_index, model_index] = int(
                        component["mask"][ymin : ymax + 1, xmin : xmax + 1].sum()
                    )
            pairs: list[tuple[int, int]] = []
            if overlap.size:
                reward = np.where(overlap > 0, 1_000_000 + overlap, 0)
                manual_indices, model_indices = linear_sum_assignment(
                    reward, maximize=True
                )
                pairs = [
                    (int(manual_index), int(model_index))
                    for manual_index, model_index in zip(
                        manual_indices, model_indices
                    )
                    if overlap[manual_index, model_index] > 0
                ]
            matched_manual = {manual_index for manual_index, _ in pairs}
            matched_components = {model_index for _, model_index in pairs}
            total_components += len(components)
            total_matches += len(pairs)
            matched_frames += bool(pairs)
            for manual_index, model_index in pairs:
                mark = marks[manual_index]
                component = components[model_index]
                matched_manual_ids.add(mark["manual_annotation_id"])
                match_rows.append(
                    {
                        "minimum_preclip_area_pixels": minimum_area,
                        "frame_id": frame_id,
                        "manual_annotation_id": mark["manual_annotation_id"],
                        "component_id": component["component_id"],
                        "overlap_pixels": int(overlap[manual_index, model_index]),
                        "component_preclip_area_pixels": component["preclip_area"],
                        "component_postclip_area_pixels": component["postclip_area"],
                        "component_preclip_eccentricity": component[
                            "preclip_eccentricity"
                        ],
                    }
                )
            frame_outcomes.append(
                {
                    "minimum_preclip_area_pixels": minimum_area,
                    "frame_id": frame_id,
                    "timestamp": overlay_by_frame[frame_id]["timestamp"],
                    "eligible_manual_objects": len(marks),
                    "retained_model_components": len(components),
                    "one_to_one_matched_pairs": len(pairs),
                    "frame_recovered": bool(pairs),
                    "unmatched_manual_objects": len(marks) - len(pairs),
                    "unmatched_model_candidates": len(components) - len(pairs),
                }
            )
            for manual_index, mark in enumerate(marks):
                pair = next(
                    (
                        (candidate_manual, candidate_model)
                        for candidate_manual, candidate_model in pairs
                        if candidate_manual == manual_index
                    ),
                    None,
                )
                component = components[pair[1]] if pair is not None else None
                manual_outcomes.append(
                    {
                        "minimum_preclip_area_pixels": minimum_area,
                        "frame_id": frame_id,
                        "manual_annotation_id": mark["manual_annotation_id"],
                        "centroid_x": mark["centroid_x"],
                        "centroid_y": mark["centroid_y"],
                        "one_to_one_matched": pair is not None,
                        "matched_component_id": (
                            component["component_id"] if component else ""
                        ),
                        "matched_component_preclip_area_pixels": (
                            component["preclip_area"] if component else ""
                        ),
                    }
                )
            for model_index, component in enumerate(components):
                component_outcomes.append(
                    {
                        "minimum_preclip_area_pixels": minimum_area,
                        "frame_id": frame_id,
                        "component_id": component["component_id"],
                        "preclip_area_pixels": component["preclip_area"],
                        "postclip_area_pixels": component["postclip_area"],
                        "preclip_eccentricity": component[
                            "preclip_eccentricity"
                        ],
                        "one_to_one_matched": model_index in matched_components,
                        "matched_manual_annotation_id": next(
                            (
                                marks[manual_index]["manual_annotation_id"]
                                for manual_index, candidate_model in pairs
                                if candidate_model == model_index
                            ),
                            "",
                        ),
                    }
                )

        if minimum_area == 100:
            canonical_matches = matched_manual_ids
        frame_interval = wilson(matched_frames, len(frame_ids))
        object_interval = wilson(total_matches, len(manual_rows))
        summary_rows.append(
            {
                "minimum_preclip_area_pixels": minimum_area,
                "evaluable_manual_positive_frames": len(frame_ids),
                "recovered_frames": matched_frames,
                "frame_recovery_percent": 100 * matched_frames / len(frame_ids),
                "frame_recovery_wilson95_low_percent": 100 * frame_interval[0],
                "frame_recovery_wilson95_high_percent": 100 * frame_interval[1],
                "eligible_manual_objects": len(manual_rows),
                "one_to_one_matched_manual_objects": total_matches,
                "manual_object_recall_percent": 100 * total_matches / len(manual_rows),
                "manual_object_recall_wilson95_low_percent": 100 * object_interval[0],
                "manual_object_recall_wilson95_high_percent": 100 * object_interval[1],
                "unmatched_manual_objects": len(manual_rows) - total_matches,
                "retained_model_components": total_components,
                "matched_model_components": total_matches,
                "unmatched_model_candidates": total_components - total_matches,
                "automated_component_match_fraction_percent": (
                    100 * total_matches / total_components
                    if total_components
                    else math.nan
                ),
            }
        )
        print(
            f"area >= {minimum_area}: frames={matched_frames}/{len(frame_ids)}, "
            f"objects={total_matches}/{len(manual_rows)}, components={total_components}",
            flush=True,
        )

    canonical = next(
        row for row in summary_rows if row["minimum_preclip_area_pixels"] == 100
    )
    expected = {
        "recovered_frames": 255,
        "one_to_one_matched_manual_objects": 263,
        "retained_model_components": 671,
    }
    mismatches = {
        key: [canonical[key], value]
        for key, value in expected.items()
        if canonical[key] != value
    }
    if mismatches:
        raise AssertionError(f"area-100 canonical reproduction failed: {mismatches}")

    for row in summary_rows:
        matched_at_area = {
            outcome["manual_annotation_id"]
            for outcome in manual_outcomes
            if outcome["minimum_preclip_area_pixels"]
            == row["minimum_preclip_area_pixels"]
            and outcome["one_to_one_matched"]
        }
        row["canonical_area100_matches_retained"] = len(
            canonical_matches & matched_at_area
        )
        row["canonical_area100_matches_lost"] = len(
            canonical_matches - matched_at_area
        )
        row["delta_frame_recovery_percentage_points_vs_area100"] = (
            row["frame_recovery_percent"] - canonical["frame_recovery_percent"]
        )
        row["delta_object_recall_percentage_points_vs_area100"] = (
            row["manual_object_recall_percent"]
            - canonical["manual_object_recall_percent"]
        )
        row["delta_unmatched_model_candidates_vs_area100"] = (
            row["unmatched_model_candidates"]
            - canonical["unmatched_model_candidates"]
        )

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manual_lookup = {
        row["manual_annotation_id"]: row for row in manual_rows
    }
    transition_rows = []
    for minimum_area in areas:
        matched_at_area = {
            row["manual_annotation_id"]
            for row in manual_outcomes
            if row["minimum_preclip_area_pixels"] == minimum_area
            and row["one_to_one_matched"]
        }
        for annotation_id in sorted(canonical_matches - matched_at_area):
            mark = manual_lookup[annotation_id]
            transition_rows.append(
                {
                    "minimum_preclip_area_pixels": minimum_area,
                    "transition_relative_to_area100": "lost_area100_match",
                    "manual_annotation_id": annotation_id,
                    "frame_id": mark["frame_id"],
                    "centroid_x": mark["centroid_x"],
                    "centroid_y": mark["centroid_y"],
                }
            )
        for annotation_id in sorted(matched_at_area - canonical_matches):
            mark = manual_lookup[annotation_id]
            transition_rows.append(
                {
                    "minimum_preclip_area_pixels": minimum_area,
                    "transition_relative_to_area100": "additional_match_vs_area100",
                    "manual_annotation_id": annotation_id,
                    "frame_id": mark["frame_id"],
                    "centroid_x": mark["centroid_x"],
                    "centroid_y": mark["centroid_y"],
                }
            )
    write_csv(output / "minimum_area_sensitivity_summary.csv", summary_rows)
    write_csv(output / "frame_outcomes_by_area.csv", frame_outcomes)
    write_csv(output / "matched_ripples_by_area.csv", match_rows)
    write_csv(
        output / "area100_match_transitions.csv",
        transition_rows,
        fields=[
            "minimum_preclip_area_pixels",
            "transition_relative_to_area100",
            "manual_annotation_id",
            "frame_id",
            "centroid_x",
            "centroid_y",
        ],
    )
    write_csv(output / "manual_object_outcomes_by_area.csv", manual_outcomes)
    write_csv(output / "model_component_outcomes_by_area.csv", component_outcomes)

    x = np.asarray(areas)
    figure, axes = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)
    axes[0, 0].plot(
        x,
        [row["frame_recovery_percent"] for row in summary_rows],
        marker="o",
        label="frame recovery",
    )
    axes[0, 0].plot(
        x,
        [row["manual_object_recall_percent"] for row in summary_rows],
        marker="s",
        label="manual-object recall",
    )
    axes[0, 0].set_ylabel("Recovery/recall (%)")
    axes[0, 0].legend()
    axes[0, 0].set_ylim(0, 100)

    axes[0, 1].plot(
        x,
        [row["one_to_one_matched_manual_objects"] for row in summary_rows],
        marker="s",
        label="matched manual ripples",
    )
    axes[0, 1].plot(
        x,
        [row["unmatched_manual_objects"] for row in summary_rows],
        marker="x",
        label="unmatched manual ripples",
    )
    axes[0, 1].set_ylabel("Manual-object count")
    axes[0, 1].legend()

    axes[1, 0].plot(
        x,
        [row["retained_model_components"] for row in summary_rows],
        marker="o",
        label="retained model components",
    )
    axes[1, 0].plot(
        x,
        [row["unmatched_model_candidates"] for row in summary_rows],
        marker="x",
        label="unmatched candidates",
    )
    axes[1, 0].set_ylabel("Model-component count")
    axes[1, 0].legend()

    axes[1, 1].plot(
        x,
        [
            row["automated_component_match_fraction_percent"]
            for row in summary_rows
        ],
        marker="o",
        color="#7B3294",
    )
    axes[1, 1].set_ylabel("Component match fraction (%)")
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].text(
        0.02,
        0.04,
        "Match fraction is not precision;\nunmatched candidates are unadjudicated.",
        transform=axes[1, 1].transAxes,
        fontsize=8,
    )
    for axis in axes.ravel():
        axis.axvline(100, color="#D55E00", linestyle="--", linewidth=1)
        axis.set_xscale("log")
        axis.set_xlabel("Minimum original component area (pixels)")
        axis.grid(alpha=0.2)
    figure.suptitle(
        "Minimum-area sensitivity with all other canonical rules fixed\n"
        "Development cohort; strict smoothed score > 0.95 and radius-100 clipping"
    )
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"minimum_area_sensitivity.{suffix}", dpi=200)
    plt.close(figure)

    object_order = sorted(
        manual_rows,
        key=lambda row: (row["frame_id"], row["manual_annotation_id"]),
    )
    row_index = {
        row["manual_annotation_id"]: index for index, row in enumerate(object_order)
    }
    area_index = {area: index for index, area in enumerate(areas)}
    matrix = np.zeros((len(object_order), len(areas)), dtype=int)
    for row in manual_outcomes:
        if row["one_to_one_matched"]:
            matrix[
                row_index[row["manual_annotation_id"]],
                area_index[row["minimum_preclip_area_pixels"]],
            ] = 1
    figure, axis = plt.subplots(figsize=(11, 7), constrained_layout=True)
    image = axis.imshow(
        matrix,
        aspect="auto",
        interpolation="none",
        cmap=matplotlib.colors.ListedColormap(["#F0F0F0", "#0072B2"]),
        origin="upper",
    )
    axis.set_xticks(np.arange(len(areas)), [str(area) for area in areas], rotation=45)
    axis.set_xlabel("Minimum original component area (pixels)")
    axis.set_ylabel("Eligible manual ripple objects (sorted by frame and ID)")
    axis.set_title(
        "One-to-one matched manual ripple objects across area cutoffs\n"
        "Blue = matched; exact identities are in matched_ripples_by_area.csv"
    )
    figure.colorbar(image, ax=axis, ticks=[0, 1], label="One-to-one matched")
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"matched_ripple_retention.{suffix}", dpi=200)
    plt.close(figure)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE_MINIMUM_AREA_DEVELOPMENT_SENSITIVITY",
        "design": {
            "varied_parameter": "minimum original connected-component area",
            "area_values_pixels": areas,
            "fixed_score_threshold_rule": f"smoothed model score > {args.threshold}",
            "connectivity": 8,
            "fixed_maximum_original_eccentricity": args.maximum_eccentricity,
            "fixed_valid_support_rule": "reject component crossing or touching admissible support boundary",
            "fixed_roi_rule": {
                "handling": "clip after area/eccentricity filters",
                "radius_pixels": args.radius,
                "center_xy": [args.center_x, args.center_y],
            },
            "manual_support": f"{args.patch_size}x{args.patch_size} pixels",
            "assignment": "maximum-cardinality one-to-one within-frame matching; positive edge requires mask overlap",
        },
        "canonical_area100_reproduction": {
            "status": "PASS",
            **expected,
            "eligible_frames": len(frame_ids),
            "eligible_manual_objects": len(manual_rows),
        },
        "inputs": {
            "manual_objects": {
                "path": str(args.manual_objects.resolve()),
                "sha256": sha256(args.manual_objects),
            },
            "overlay_manifest": {
                "path": str(args.overlay_manifest.resolve()),
                "sha256": sha256(args.overlay_manifest),
            },
            "detections": {
                "path": str(args.detections.resolve()),
                "sha256": sha256(args.detections),
            },
        },
        "limitations": [
            "This is a one-factor development sensitivity analysis on the same manual-positive cohort, not independent test performance.",
            "The manual catalog is not an exhaustive negative reference; unmatched model components are unadjudicated candidates, not confirmed false positives.",
            "Specificity, false-positive rate, object precision, and F1 remain unavailable without independently reviewed negative frames and candidate adjudication.",
            "This sensitivity curve can describe tradeoffs but must not be used to select a final cutoff and then claim unbiased performance on the same cohort.",
        ],
        "results": summary_rows,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    report = [
        "# Minimum connected-component area sensitivity",
        "",
        "Only the minimum original component area was varied. The CNN score maps, strict "
        "smoothed-score threshold > 0.95, eight-connectivity, eccentricity limit, valid-support "
        "rule, radius-100 clipping, manual 41×41 supports, and maximum-cardinality one-to-one "
        "matching were held fixed.",
        "",
        "This is development sensitivity, not an independent test or a basis for claiming "
        "specificity. Unmatched model components remain unadjudicated candidates.",
        "",
        "| Minimum area | Recovered frames | Matched manual ripples | Manual-object recall | Retained components | Unmatched candidates | Component match fraction* |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        report.append(
            f"| {row['minimum_preclip_area_pixels']} | "
            f"{row['recovered_frames']}/{row['evaluable_manual_positive_frames']} "
            f"({row['frame_recovery_percent']:.1f}%) | "
            f"{row['one_to_one_matched_manual_objects']}/{row['eligible_manual_objects']} | "
            f"{row['manual_object_recall_percent']:.1f}% | "
            f"{row['retained_model_components']} | "
            f"{row['unmatched_model_candidates']} | "
            f"{row['automated_component_match_fraction_percent']:.1f}% |"
        )
    report.extend(
        [
            "",
            "\\*Component match fraction is not precision because unmatched components have not been adjudicated.",
            "",
            "The area-100 row reproduced the adopted canonical accounting exactly: "
            "255/336 recovered frames, 263/407 one-to-one manual-object matches, and "
            "671 retained model components.",
            "",
        ]
    )
    (output / "README.md").write_text("\n".join(report))
    print(json.dumps(manifest["canonical_area100_reproduction"], indent=2))


if __name__ == "__main__":
    main()
