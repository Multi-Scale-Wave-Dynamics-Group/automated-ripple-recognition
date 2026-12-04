#!/usr/bin/env python3
"""Build matched/unmatched radial-ROI frame visualizations for Reviewer 1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.ndimage import rotate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_reviewer1_radius100_patches import (
    ROI_CENTER,
    ROI_RADIUS,
    THRESHOLD,
    load_source,
    manual_support,
    roi_detection_id,
    read_csv,
    retained_components,
    sha256,
)
from scripts.mark_manual_locations import mad_display


def display_statistics(
    difference: np.ndarray,
) -> tuple[float, float, float, float]:
    finite = difference[np.isfinite(difference)]
    if not finite.size:
        raise ValueError("time-difference frame has no finite pixels")
    low, high = (float(value) for value in np.percentile(finite, [1, 99]))
    if high <= low:
        low, high = float(finite.min()), float(finite.max())
    if high <= low:
        high = low + 1.0
    center = float(np.median(finite))
    spread = float(np.median(np.abs(finite - center)))
    if not np.isfinite(spread) or spread <= 0:
        raise ValueError("time-difference frame has invalid MAD")
    return low, high, center, spread


def render_composite(
    output: Path,
    difference: np.ndarray,
    normalized: np.ndarray,
    original_low: float,
    original_high: float,
    marks: list[dict[str, Any]],
    components: list[dict[str, Any]],
    manual_overlap: list[bool],
    model_overlap: list[bool],
    frame_id: str,
    timestamp: str,
    classification: str,
    roi_radius: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Rectangle

    height, width = normalized.shape
    figure, axes = plt.subplots(
        1, 3, figsize=(17.5, 6.4), constrained_layout=True
    )
    axes[0].imshow(
        difference,
        cmap="gray",
        origin="upper",
        vmin=original_low,
        vmax=original_high,
    )
    axes[0].set_title("1. Original signed TD (current − previous)")
    axes[1].imshow(normalized, cmap="gray", origin="upper", vmin=0, vmax=1)
    axes[1].set_title("2. MAD-normalized TD")
    axis = axes[2]
    axis.imshow(normalized, cmap="gray", origin="upper", vmin=0, vmax=1)
    axis.set_title("3. >0.99 contours and manual supports")

    for index, component in enumerate(components, 1):
        matched = model_overlap[index - 1]
        color = "#00E676" if matched else "#FF9800"
        axis.contour(
            component["mask"].astype(float),
            levels=[0.5],
            colors=[color],
            linewidths=1.8,
            linestyles="solid" if matched else "dashed",
        )
        axis.text(
            float(component["bbox_xmin"]),
            float(component["bbox_ymin"]) - 2,
            f"C{index}",
            color=color,
            fontsize=7,
            weight="bold",
            bbox={"facecolor": "black", "alpha": 0.5, "edgecolor": "none", "pad": 1},
        )

    for index, mark in enumerate(marks, 1):
        row = mark["row"]
        x0, y0, x1, y1 = mark["bounds"]
        matched = manual_overlap[index - 1]
        color = "#00FFFF" if matched else "#FF1744"
        axis.add_patch(
            Rectangle(
                (x0 - 0.5, y0 - 0.5),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=color,
                linewidth=1.7,
                linestyle="solid" if matched else "dashed",
            )
        )
        axis.scatter(
            [float(row["centroid_x"])],
            [float(row["centroid_y"])],
            marker="+" if matched else "x",
            color=color,
            s=70,
            linewidths=1.8,
        )
        axis.text(
            float(row["centroid_x"]) + 4,
            float(row["centroid_y"]) - 4,
            f"M{index}",
            color=color,
            fontsize=7,
            weight="bold",
            bbox={"facecolor": "black", "alpha": 0.5, "edgecolor": "none", "pad": 1},
        )

    axis.add_patch(
        Circle(
            ROI_CENTER,
            roi_radius,
            fill=False,
            edgecolor="#FFFF00",
            linewidth=1.0,
            linestyle=":",
        )
    )
    for panel in axes:
        panel.set_xlim(-0.5, width - 0.5)
        panel.set_ylim(height - 0.5, -0.5)
        panel.set_xlabel("x (column)")
        panel.set_ylabel("y (row)")
    figure.suptitle(
        f"{frame_id} | {timestamp}\n"
        f"{classification}: {len(marks)} manual support(s), "
        f"{len(components)} retained >0.99 component(s)"
    )
    handles = [
        Line2D([], [], color="#00FFFF", linewidth=1.7, label="overlapped manual 41×41 support"),
        Line2D([], [], color="#FF1744", linestyle="--", linewidth=1.7, label="manual-only support"),
        Line2D([], [], color="#00E676", linewidth=1.8, label="component overlapping manual support"),
        Line2D([], [], color="#FF9800", linestyle="--", linewidth=1.8, label="model-only component"),
        Line2D([], [], color="#FFFF00", linestyle=":", linewidth=1.0, label=f"radius-{roi_radius:g} ROI"),
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=7,
        framealpha=0.9,
    )
    figure.savefig(output, dpi=150)
    plt.close(figure)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output", type=Path, default=Path("reviewer1_response/frame_review")
    )
    parser.add_argument("--radius", type=float, default=ROI_RADIUS)
    args = parser.parse_args()
    radius = float(args.radius)
    if radius <= 0:
        raise ValueError("radius must be positive")
    radius_label = f"{radius:g}"

    repo = args.repo.resolve()
    output = args.output if args.output.is_absolute() else repo / args.output
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} exists and is non-empty")
    matched_dir = output / "matched"
    unmatched_dir = output / "unmatched"
    matched_dir.mkdir(parents=True)
    unmatched_dir.mkdir()

    manual_path = (
        repo / "outputs/manual_location_validation_20260722/"
        "manual_location_overlay_manifest.csv"
    )
    inference_path = (
        repo / "outputs/manual_location_validation_20260722/"
        "model_095_r100clip_timediff_overlay_manifest.csv"
    )
    image_path = (
        repo / "outputs/reconstructed_ablation_corrected/prepared/image_manifest.csv"
    )
    manuals = read_csv(manual_path)
    inference = {row["frame_id"]: row for row in read_csv(inference_path)}
    images = {row["image_id"]: row for row in read_csv(image_path)}
    shape = (int(manuals[0]["image_height"]), int(manuals[0]["image_width"]))
    yy, xx = np.indices(shape)
    roi = (
        (xx - ROI_CENTER[0]) ** 2 + (yy - ROI_CENTER[1]) ** 2
        <= radius**2
    )

    manual_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manuals:
        support, bounds = manual_support(row, shape)
        if bool((support & ~roi).any()):
            continue
        manual_by_frame[row["frame_id"]].append(
            {"row": row, "support": support, "bounds": bounds}
        )

    manifest: list[dict[str, Any]] = []
    object_rows: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    for frame_id in sorted(manual_by_frame):
        frame = inference[frame_id]
        marks = manual_by_frame[frame_id]
        if not frame["inference_status"].startswith("created"):
            unavailable.append(
                {
                    "frame_id": frame_id,
                    "timestamp": frame["timestamp"],
                    "manual_support_count": len(marks),
                    "inference_status": frame["inference_status"],
                    "exclusion_reason": frame["exclusion_reason"],
                }
            )
            continue

        with np.load(frame["score_cache_path"]) as stored:
            score_grid = stored["score_grid"]
        components = retained_components(score_grid, shape, roi)
        for component in components:
            component["frame_detection_id"] = roi_detection_id(
                frame_id, component["mask"], radius
            )

        overlap = np.zeros((len(marks), len(components)), dtype=int)
        for manual_index, mark in enumerate(marks):
            for model_index, component in enumerate(components):
                overlap[manual_index, model_index] = int(
                    (mark["support"] & component["mask"]).sum()
                )
        manual_overlap = [
            bool(overlap[index].any()) for index in range(len(marks))
        ]
        model_overlap = [
            bool(overlap[:, index].any()) for index in range(len(components))
        ]
        classification = (
            "matched"
            if all(manual_overlap) and all(model_overlap)
            else "unmatched"
        )
        frame_output = (
            matched_dir if classification == "matched" else unmatched_dir
        )

        current_path = images[frame_id]["source_filename"]
        previous_path = images[frame["previous_frame_id"]]["source_filename"]
        current = load_source(current_path)
        previous = load_source(previous_path)
        difference = rotate(current - previous, 90, reshape=False)
        composite_path = (
            frame_output / f"{frame_id}_td_mad_contour_comparison.png"
        )
        low, high, center, spread = display_statistics(difference)
        normalized = mad_display(difference)
        render_composite(
            composite_path,
            difference,
            normalized,
            low,
            high,
            marks,
            components,
            manual_overlap,
            model_overlap,
            frame_id,
            frame["timestamp"],
            classification,
            radius,
        )

        manifest.append(
            {
                "frame_id": frame_id,
                "timestamp": frame["timestamp"],
                "observing_night": frame["observing_night"],
                "classification": classification,
                "classification_rule": (
                    "matched iff every manual support overlaps >=1 component "
                    "and every component overlaps >=1 manual support"
                ),
                "manual_support_count": len(marks),
                "manual_supports_with_overlap": sum(manual_overlap),
                "manual_only_supports": len(marks) - sum(manual_overlap),
                "model_component_count": len(components),
                "model_components_with_overlap": sum(model_overlap),
                "model_only_components": len(components) - sum(model_overlap),
                "original_td_display_p01": low,
                "original_td_display_p99": high,
                "mad_center": center,
                "mad_spread": spread,
                "composite_plot_path": str(composite_path.relative_to(output)),
                "composite_plot_sha256": sha256(composite_path),
            }
        )
        for index, mark in enumerate(marks):
            object_rows.append(
                {
                    "frame_id": frame_id,
                    "classification": classification,
                    "object_type": "manual_support",
                    "frame_review_label": f"M{index + 1}",
                    "object_id": mark["row"]["manual_annotation_id"],
                    "center_x": mark["row"]["centroid_x"],
                    "center_y": mark["row"]["centroid_y"],
                    "overlaps_opposite_type": manual_overlap[index],
                    "overlap_pixels_max": (
                        int(overlap[index].max()) if overlap.shape[1] else 0
                    ),
                }
            )
        for index, component in enumerate(components):
            object_rows.append(
                {
                    "frame_id": frame_id,
                    "classification": classification,
                    "object_type": "model_component",
                    "frame_review_label": f"C{index + 1}",
                    "object_id": component["frame_detection_id"],
                    "center_x": "",
                    "center_y": "",
                    "overlaps_opposite_type": model_overlap[index],
                    "overlap_pixels_max": (
                        int(overlap[:, index].max()) if overlap.shape[0] else 0
                    ),
                }
            )

    write_csv(output / "frame_manifest.csv", manifest)
    write_csv(output / "object_overlap_manifest.csv", object_rows)
    write_csv(output / "inference_unavailable.csv", unavailable)
    matched_count = sum(row["classification"] == "matched" for row in manifest)
    unmatched_count = len(manifest) - matched_count
    summary = {
        "scope": f"radius-{radius_label} manually positive validation cohort",
        "threshold_rule": "interpolated_Hamming_smoothed_score > 0.99",
        "frame_classification": (
            "matched iff every manual 41x41 support overlaps at least one retained "
            "model component and every retained model component overlaps at least "
            "one manual support; otherwise unmatched"
        ),
        "evaluable_frames": len(manifest),
        "matched_frames": matched_count,
        "unmatched_frames": unmatched_count,
        "inference_unavailable_frames": len(unavailable),
        "plots_per_evaluable_frame": 1,
        "subplots_per_plot": 3,
        "original_td_view": (
            "raw signed current-minus-previous time difference, mapped from the "
            "frame-specific 1st-99th percentiles to grayscale for display"
        ),
        "mad_view": "clip((TD - median)/(8*MAD) + 0.5, 0, 1)",
        "overlay_view": (
            "MAD-normalized TD with manual 41x41 supports, filled-component "
            f"boundaries at >0.99, and the radius-{radius_label} ROI"
        ),
        "coordinate_convention": (
            "zero-based image[y,x], x=column, y=row, origin=upper-left"
        ),
        "source_hashes": {
            "manual_annotations": sha256(manual_path),
            "inference_manifest": sha256(inference_path),
            "image_manifest": sha256(image_path),
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "README.md").write_text(
        f"# Radius-{radius_label} matched/unmatched frame review\n\n"
        "`matched/` contains frames with strict mutual coverage: every manual "
        "41x41 support overlaps at least one retained >0.99 model component, "
        "and every retained component overlaps at least one manual support. "
        "`unmatched/` contains every other evaluable frame.\n\n"
        "Each matched/unmatched directory contains one three-panel PNG per "
        "frame, named by frame ID. The panels show: (1) the "
        "raw signed current-minus-previous time difference displayed using its "
        "1st-99th percentiles, (2) the full-frame MAD-normalized time "
        "difference, and (3) the MAD-normalized view with manual supports, "
        "retained component contours, and the "
        f"radius-{radius_label} boundary. The PNG views are display products; numerical "
        "scaling values and source identifiers are recorded in the manifest.\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
