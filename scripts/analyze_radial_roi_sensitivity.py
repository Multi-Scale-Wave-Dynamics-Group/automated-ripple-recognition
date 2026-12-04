#!/usr/bin/env python3
"""Frame-level manual validation across prespecified circular image ROIs."""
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


def percent(value: int, total: int) -> float:
    return 100.0 * value / total if total else math.nan


def summarize_group(rows: list[dict[str, Any]], radius: int, scope: str, season: str = "all"):
    eligible = [row for row in rows if row["roi_manual_positive"]]
    evaluated = [row for row in eligible if row["inference_available"]]
    unavailable = [row for row in eligible if not row["inference_available"]]

    def endpoint(key: str):
        successes = sum(bool(row[key]) for row in evaluated)
        low, high = wilson(successes, len(evaluated))
        return successes, percent(successes, len(evaluated)), 100 * low, 100 * high

    any_count, any_pct, any_low, any_high = endpoint("any_model_region_in_roi")
    overlap_count, overlap_pct, overlap_low, overlap_high = endpoint("support_overlap_match")
    strict_count, strict_pct, strict_low, strict_high = endpoint("strict_point_match")
    annotation_total = sum(int(row["eligible_manual_annotation_count"]) for row in evaluated)
    annotation_overlap = sum(int(row["support_overlap_manual_annotation_count"]) for row in evaluated)
    annotation_strict = sum(int(row["strict_point_manual_annotation_count"]) for row in evaluated)
    ann_low, ann_high = wilson(annotation_overlap, annotation_total)
    strict_ann_low, strict_ann_high = wilson(annotation_strict, annotation_total)
    return {
        "radius_pixels": radius,
        "scope": scope,
        "season": season,
        "manual_positive_frames_in_roi": len(eligible),
        "evaluated_manual_positive_frames": len(evaluated),
        "unavailable_manual_positive_frames": len(unavailable),
        "frames_with_any_model_region": any_count,
        "frame_presence_recovery_percent": any_pct,
        "frame_presence_wilson95_low_percent": any_low,
        "frame_presence_wilson95_high_percent": any_high,
        "frames_with_support_overlap": overlap_count,
        "frame_support_overlap_recovery_percent": overlap_pct,
        "frame_support_overlap_wilson95_low_percent": overlap_low,
        "frame_support_overlap_wilson95_high_percent": overlap_high,
        "frames_with_strict_point_match": strict_count,
        "frame_strict_point_recovery_percent": strict_pct,
        "frame_strict_point_wilson95_low_percent": strict_low,
        "frame_strict_point_wilson95_high_percent": strict_high,
        "eligible_manual_annotations": annotation_total,
        "manual_annotations_with_support_overlap": annotation_overlap,
        "annotation_support_overlap_recovery_percent": percent(annotation_overlap, annotation_total),
        "annotation_support_overlap_wilson95_low_percent": 100 * ann_low,
        "annotation_support_overlap_wilson95_high_percent": 100 * ann_high,
        "manual_annotations_with_strict_point_match": annotation_strict,
        "annotation_strict_point_recovery_percent": percent(annotation_strict, annotation_total),
        "annotation_strict_point_wilson95_low_percent": 100 * strict_ann_low,
        "annotation_strict_point_wilson95_high_percent": 100 * strict_ann_high,
        "eligible_model_regions_on_evaluated_frames": sum(int(row["eligible_model_region_count"]) for row in evaluated),
        "model_regions_overlapping_manual_support": sum(int(row["support_overlap_model_region_count"]) for row in evaluated),
        "unmatched_model_candidate_regions": sum(int(row["unmatched_model_candidate_region_count"]) for row in evaluated),
    }


def make_figure(summary_rows: list[dict[str, Any]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [row for row in summary_rows if row["scope"] == "overall"]
    radii = [int(row["radius_pixels"]) for row in rows]
    endpoints = [
        ("frame_presence_recovery_percent", "frame_presence_wilson95_low_percent", "frame_presence_wilson95_high_percent", "Any component in ROI", "#0072B2"),
        ("frame_support_overlap_recovery_percent", "frame_support_overlap_wilson95_low_percent", "frame_support_overlap_wilson95_high_percent", "Component intersects manual support", "#D55E00"),
        ("frame_strict_point_recovery_percent", "frame_strict_point_wilson95_low_percent", "frame_strict_point_wilson95_high_percent", "Manual center inside component", "#009E73"),
    ]
    fig, axis = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
    for value_key, low_key, high_key, label, color in endpoints:
        values = [float(row[value_key]) for row in rows]
        lower = [value - float(row[low_key]) for value, row in zip(values, rows)]
        upper = [float(row[high_key]) - value for value, row in zip(values, rows)]
        axis.errorbar(radii, values, yerr=[lower, upper], marker="o", linewidth=2,
                      capsize=4, color=color, label=label)
    axis.set_xticks(radii)
    axis.set_xlabel("Circular ROI radius (pixels)")
    axis.set_ylabel("Recovery among evaluable manual-positive frames (%)")
    axis.set_ylim(0, 105)
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    axis.set_title("Frame-level radial-ROI sensitivity")
    fig.savefig(output / "frame_level_radial_roi_sensitivity.png", dpi=220)
    fig.savefig(output / "frame_level_radial_roi_sensitivity.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-annotations", type=Path, required=True)
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--model-detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radii", type=int, nargs="+", default=[85, 100, 125])
    parser.add_argument("--center-x", type=float, default=212.5)
    parser.add_argument("--center-y", type=float, default=203.5)
    parser.add_argument("--manual-half-size", type=int, default=20)
    args = parser.parse_args()

    import numpy as np

    if sorted(set(args.radii)) != args.radii or any(radius <= 0 for radius in args.radii):
        raise ValueError("radii must be unique, positive, and increasing")
    manual = read_csv(args.manual_annotations)
    frames = read_csv(args.frame_manifest)
    detections = read_csv(args.model_detections)
    by_manual: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manual:
        by_manual[row["frame_id"]].append(row)
    for row in detections:
        by_model[row["frame_id"]].append({**row, "mask": decode_rle(row["mask_rle"])})

    height = int(detections[0]["image_height"])
    width = int(detections[0]["image_width"])
    yy, xx = np.indices((height, width))
    detailed: list[dict[str, Any]] = []
    annotation_rows: list[dict[str, Any]] = []
    region_rows: list[dict[str, Any]] = []

    for radius in args.radii:
        roi = (xx - args.center_x) ** 2 + (yy - args.center_y) ** 2 <= radius**2
        for frame in frames:
            frame_id = frame["frame_id"]
            marks = by_manual[frame_id]
            models = by_model.get(frame_id, [])
            eligible_marks = []
            for mark in marks:
                center_x = int(round(float(mark["centroid_x"])))
                center_y = int(round(float(mark["centroid_y"])))
                xmin, xmax = center_x - args.manual_half_size, center_x + args.manual_half_size
                ymin, ymax = center_y - args.manual_half_size, center_y + args.manual_half_size
                eligible = (
                    0 <= xmin <= xmax < width and 0 <= ymin <= ymax < height
                    and bool(roi[ymin, xmin]) and bool(roi[ymin, xmax])
                    and bool(roi[ymax, xmin]) and bool(roi[ymax, xmax])
                )
                annotation_rows.append(
                    {
                        "radius_pixels": radius,
                        "frame_id": frame_id,
                        "manual_annotation_id": mark["manual_annotation_id"],
                        "centroid_x": mark["centroid_x"],
                        "centroid_y": mark["centroid_y"],
                        "full_41x41_support_inside_roi": eligible,
                        "inference_available": frame["inference_status"].startswith("created"),
                        "support_overlap_match": False,
                        "strict_point_match": False,
                    }
                )
                if eligible:
                    eligible_marks.append((mark, xmin, xmax, ymin, ymax, len(annotation_rows) - 1))

            eligible_models = []
            for model in models:
                inside = not bool(np.any(model["mask"] & ~roi))
                region_rows.append(
                    {
                        "radius_pixels": radius,
                        "frame_id": frame_id,
                        "frame_detection_id": model["frame_detection_id"],
                        "centroid_x": model["centroid_x"],
                        "centroid_y": model["centroid_y"],
                        "entire_component_inside_roi": inside,
                        "overlaps_eligible_manual_support": False,
                    }
                )
                if inside:
                    eligible_models.append((model, len(region_rows) - 1))

            overlap_mark_ids: set[str] = set()
            strict_mark_ids: set[str] = set()
            overlap_model_ids: set[str] = set()
            for mark, xmin, xmax, ymin, ymax, annotation_index in eligible_marks:
                center_x = int(round(float(mark["centroid_x"])))
                center_y = int(round(float(mark["centroid_y"])))
                for model, region_index in eligible_models:
                    model_id = model["frame_detection_id"]
                    if bool(np.any(model["mask"][ymin : ymax + 1, xmin : xmax + 1])):
                        overlap_mark_ids.add(mark["manual_annotation_id"])
                        overlap_model_ids.add(model_id)
                        annotation_rows[annotation_index]["support_overlap_match"] = True
                        region_rows[region_index]["overlaps_eligible_manual_support"] = True
                    if bool(model["mask"][center_y, center_x]):
                        strict_mark_ids.add(mark["manual_annotation_id"])
                        annotation_rows[annotation_index]["strict_point_match"] = True

            eligible_model_ids = {model["frame_detection_id"] for model, _ in eligible_models}
            detailed.append(
                {
                    "radius_pixels": radius,
                    "frame_id": frame_id,
                    "timestamp": frame["timestamp"],
                    "observing_night": frame["observing_night"],
                    "season": marks[0]["season"],
                    "inference_available": frame["inference_status"].startswith("created"),
                    "inference_status": frame["inference_status"],
                    "roi_manual_positive": bool(eligible_marks),
                    "eligible_manual_annotation_count": len(eligible_marks),
                    "eligible_model_region_count": len(eligible_models),
                    "any_model_region_in_roi": bool(eligible_models),
                    "support_overlap_match": bool(overlap_mark_ids),
                    "strict_point_match": bool(strict_mark_ids),
                    "support_overlap_manual_annotation_count": len(overlap_mark_ids),
                    "strict_point_manual_annotation_count": len(strict_mark_ids),
                    "support_overlap_model_region_count": len(overlap_model_ids),
                    "unmatched_model_candidate_region_count": len(eligible_model_ids - overlap_model_ids),
                }
            )

    summary_rows = []
    for radius in args.radii:
        radius_rows = [row for row in detailed if row["radius_pixels"] == radius]
        summary_rows.append(summarize_group(radius_rows, radius, "overall"))
        for season in ("spring", "summer", "autumn", "winter"):
            season_rows = [row for row in radius_rows if row["season"] == season]
            summary_rows.append(summarize_group(season_rows, radius, "season", season))

    # Hold the manual cohort fixed at the smallest ROI while expanding only
    # model-component eligibility. This separates boundary sensitivity from
    # the changing manual-frame composition in the primary per-ROI summaries.
    core_radius = args.radii[0]
    core_annotations_by_frame: dict[str, list[str]] = defaultdict(list)
    for row in annotation_rows:
        if (
            row["radius_pixels"] == core_radius
            and row["full_41x41_support_inside_roi"]
            and row["inference_available"]
        ):
            core_annotations_by_frame[row["frame_id"]].append(row["manual_annotation_id"])
    detail_lookup = {(row["radius_pixels"], row["frame_id"]): row for row in detailed}
    annotation_lookup = {
        (row["radius_pixels"], row["manual_annotation_id"]): row for row in annotation_rows
    }
    common_core_rows = []
    for radius in args.radii:
        frame_total = len(core_annotations_by_frame)
        any_count = 0
        overlap_count = 0
        strict_count = 0
        annotation_total = sum(len(ids) for ids in core_annotations_by_frame.values())
        annotation_overlap = 0
        annotation_strict = 0
        for frame_id, annotation_ids in core_annotations_by_frame.items():
            detail = detail_lookup[(radius, frame_id)]
            any_count += bool(detail["any_model_region_in_roi"])
            frame_overlap = False
            frame_strict = False
            for annotation_id in annotation_ids:
                annotation = annotation_lookup[(radius, annotation_id)]
                annotation_overlap += bool(annotation["support_overlap_match"])
                annotation_strict += bool(annotation["strict_point_match"])
                frame_overlap = frame_overlap or bool(annotation["support_overlap_match"])
                frame_strict = frame_strict or bool(annotation["strict_point_match"])
            overlap_count += frame_overlap
            strict_count += frame_strict
        any_low, any_high = wilson(any_count, frame_total)
        overlap_low, overlap_high = wilson(overlap_count, frame_total)
        strict_low, strict_high = wilson(strict_count, frame_total)
        ann_low, ann_high = wilson(annotation_overlap, annotation_total)
        common_core_rows.append(
            {
                "manual_core_radius_pixels": core_radius,
                "model_roi_radius_pixels": radius,
                "fixed_evaluated_manual_positive_frames": frame_total,
                "fixed_eligible_manual_annotations": annotation_total,
                "frames_with_any_model_region": any_count,
                "frame_presence_recovery_percent": percent(any_count, frame_total),
                "frame_presence_wilson95_low_percent": 100 * any_low,
                "frame_presence_wilson95_high_percent": 100 * any_high,
                "frames_with_support_overlap": overlap_count,
                "frame_support_overlap_recovery_percent": percent(overlap_count, frame_total),
                "frame_support_overlap_wilson95_low_percent": 100 * overlap_low,
                "frame_support_overlap_wilson95_high_percent": 100 * overlap_high,
                "frames_with_strict_point_match": strict_count,
                "frame_strict_point_recovery_percent": percent(strict_count, frame_total),
                "frame_strict_point_wilson95_low_percent": 100 * strict_low,
                "frame_strict_point_wilson95_high_percent": 100 * strict_high,
                "manual_annotations_with_support_overlap": annotation_overlap,
                "annotation_support_overlap_recovery_percent": percent(annotation_overlap, annotation_total),
                "annotation_support_overlap_wilson95_low_percent": 100 * ann_low,
                "annotation_support_overlap_wilson95_high_percent": 100 * ann_high,
                "manual_annotations_with_strict_point_match": annotation_strict,
                "annotation_strict_point_recovery_percent": percent(annotation_strict, annotation_total),
            }
        )

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "radius_summary.csv", [row for row in summary_rows if row["scope"] == "overall"])
    write_csv(output / "radius_season_summary.csv", [row for row in summary_rows if row["scope"] == "season"])
    write_csv(output / "common_core_radius_summary.csv", common_core_rows)
    write_csv(output / "frame_level_results.csv", detailed)
    write_csv(output / "annotation_level_results.csv", annotation_rows)
    write_csv(output / "model_region_roi_status.csv", region_rows)
    make_figure(summary_rows, output)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE_FRAME_LEVEL_RADIAL_ROI_SENSITIVITY",
        "radii_pixels": args.radii,
        "roi_center_xy": [args.center_x, args.center_y],
        "roi_center_basis": "geometric center of 426x408 display; optical/zenith calibration unavailable",
        "manual_eligibility": "entire rounded-center 41x41 manual support lies inside circular ROI",
        "model_eligibility": "entire retained threshold-component RLE mask lies inside circular ROI",
        "primary_endpoint": "among evaluable ROI-manual-positive frames, at least one eligible model component intersects at least one eligible manual 41x41 support",
        "secondary_endpoints": [
            "any eligible model component on the manual-positive frame",
            "rounded manual center lies inside an eligible model component",
            "annotation-level support overlap and strict-point recovery",
            "common-core comparison holding the radius-85 manual cohort fixed while expanding model ROI",
        ],
        "unavailable_policy": "frames without a valid 118.5-121.5 s predecessor are reported unavailable and excluded from recovery denominators",
        "interpretation_limit": "manual-positive frame cohort supports recovery/sensitivity, not specificity or positive predictive value",
        "inputs": {
            "manual_annotations": {"path": str(args.manual_annotations.resolve()), "sha256": sha256(args.manual_annotations)},
            "frame_manifest": {"path": str(args.frame_manifest.resolve()), "sha256": sha256(args.frame_manifest)},
            "model_detections": {"path": str(args.model_detections.resolve()), "sha256": sha256(args.model_detections)},
        },
        "counts": {
            "source_manual_annotations": len(manual),
            "source_manual_positive_frames": len(frames),
            "source_model_components": len(detections),
        },
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    lines = [
        "# Frame-level radial-ROI sensitivity",
        "",
        "Circular ROIs are centered at the geometric image center `(212.5, 203.5)`. This is a pixel-domain sensitivity analysis, not a calibrated zenith-angle analysis.",
        "",
        "The primary endpoint is same-frame spatial correspondence: at least one fully eligible model component intersects at least one fully eligible manual 41x41 support. Frames lacking a valid two-minute predecessor are unavailable and excluded from recovery denominators.",
        "",
        "| Radius | Evaluable manual-positive frames | Any-component recovery | Support-overlap recovery | Strict-point recovery | Eligible annotations | Annotation support-overlap recovery |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        if row["scope"] != "overall":
            continue
        lines.append(
            f"| {row['radius_pixels']} | {row['evaluated_manual_positive_frames']} | "
            f"{row['frame_presence_recovery_percent']:.1f}% | "
            f"{row['frame_support_overlap_recovery_percent']:.1f}% | "
            f"{row['frame_strict_point_recovery_percent']:.1f}% | "
            f"{row['eligible_manual_annotations']} | "
            f"{row['annotation_support_overlap_recovery_percent']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Fixed radius-85 manual cohort",
            "",
            "This comparison holds the evaluable radius-85 manual frames and annotations fixed while allowing model components from progressively larger ROIs. It separates model-boundary sensitivity from changes in manual-cohort composition.",
            "",
            "| Model ROI radius | Fixed frames | Support-overlap recovery | Strict-point recovery | Annotation support-overlap recovery |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in common_core_rows:
        lines.append(
            f"| {row['model_roi_radius_pixels']} | {row['fixed_evaluated_manual_positive_frames']} | "
            f"{row['frame_support_overlap_recovery_percent']:.1f}% | "
            f"{row['frame_strict_point_recovery_percent']:.1f}% | "
            f"{row['annotation_support_overlap_recovery_percent']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "Unmatched model components are candidate regions, not confirmed false positives, because all source frames are manual-positive and no quiet-frame control cohort is included.",
        ]
    )
    (output / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": manifest["status"], "output": str(output), "summary": [row for row in summary_rows if row["scope"] == "overall"]}, indent=2))


if __name__ == "__main__":
    main()
