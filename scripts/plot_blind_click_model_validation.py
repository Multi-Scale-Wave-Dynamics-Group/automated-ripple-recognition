#!/usr/bin/env python3
"""Plot one-to-one blind-click versus retained-model-component validation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ripple_rebuttal.manual_validation import smooth_hamming
from scripts.analyze_radius150_seasonal_events import (
    maximum_cardinality_pairs,
    stable_detection_id,
)
from scripts.infer_timediff_contours import extract_regions, valid_model_support
from scripts.mark_manual_locations import display_limits, mad_display


FRAME_FIELDS = [
    "review_order",
    "blind_frame_id",
    "frame_id",
    "timestamp",
    "season",
    "classification",
    "blind_click_count",
    "model_component_count",
    "matched_pair_count",
    "unmatched_blind_click_count",
    "unmatched_model_component_count",
    "plot_path",
]
MATCH_FIELDS = [
    "review_order",
    "blind_frame_id",
    "frame_id",
    "blind_click_id",
    "frame_detection_id",
    "support_overlap_pixels",
    "centroid_distance_pixels",
]
UNMATCHED_CLICK_FIELDS = [
    "review_order",
    "blind_frame_id",
    "frame_id",
    "blind_click_id",
    "x",
    "y",
]
UNMATCHED_MODEL_FIELDS = [
    "review_order",
    "blind_frame_id",
    "frame_id",
    "frame_detection_id",
    "centroid_x",
    "centroid_y",
    "area_pixels",
    "max_score",
]
UNAVAILABLE_FIELDS = [
    "review_order",
    "blind_frame_id",
    "frame_id",
    "timestamp",
    "reason",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare completed blind human clicks with retained model components "
            "and separate plots by whether every blind click was matched."
        )
    )
    parser.add_argument("--frame-review", type=Path, required=True)
    parser.add_argument("--blind-clicks", type=Path, required=True)
    parser.add_argument("--reviewer-manifest", type=Path, required=True)
    parser.add_argument("--randomization-key", type=Path, required=True)
    parser.add_argument("--inference-manifest", type=Path, required=True)
    parser.add_argument("--model-components", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--minimum-area", type=int, default=100)
    parser.add_argument("--maximum-eccentricity", type=float, default=0.95)
    parser.add_argument("--roi-center-x", type=float, default=212.5)
    parser.add_argument("--roi-center-y", type=float, default=203.5)
    parser.add_argument("--roi-radius", type=float, default=150.0)
    parser.add_argument("--support-size", type=int, default=41)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output directory",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(
    path: Path, fields: list[str], rows: list[dict[str, Any]]
) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def bool_value(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def load_rotated(path: str) -> tuple[np.ndarray, tuple[int, int]]:
    import xarray as xr
    from scipy.ndimage import rotate

    with xr.open_dataset(path) as dataset:
        image = np.squeeze(dataset["IMAGEDATA0"].values).astype(float)
    if image.ndim != 2:
        raise ValueError(f"expected a 2-D IMAGEDATA0 array in {path}")
    return rotate(image, 90, reshape=False), image.shape


def build_regions(
    frame_id: str,
    score_cache_path: str,
    unrotated_shape: tuple[int, int],
    display_shape: tuple[int, int],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], np.ndarray, tuple[int, int, int, int]]:
    with np.load(score_cache_path) as stored:
        score_grid = stored["score_grid"]
    full_score = smooth_hamming(
        score_grid,
        display_shape[0],
        display_shape[1],
        args.support_size,
        args.stride,
    )
    valid_support, _, bounds = valid_model_support(
        unrotated_shape, display_shape
    )
    yy, xx = np.indices(display_shape)
    roi = (
        (xx - args.roi_center_x) ** 2
        + (yy - args.roi_center_y) ** 2
        <= args.roi_radius**2
    )
    regions = extract_regions(
        full_score,
        valid_support,
        args.threshold,
        args.minimum_area,
        args.maximum_eccentricity,
        roi=roi,
        roi_handling="clip",
    )
    for region in regions:
        region["frame_detection_id"] = stable_detection_id(
            frame_id, region["mask"], 8, args.roi_radius
        )
    return regions, full_score, bounds


def apply_bounds(axis, bounds: tuple[int, int, int, int]) -> None:
    xmin, xmax, ymin, ymax = bounds
    axis.set_xlim(xmin - 0.5, xmax + 0.5)
    axis.set_ylim(ymax + 0.5, ymin - 0.5)
    axis.set_xlabel("x (column)")
    axis.set_ylabel("y (row)")


def render_plot(
    output: Path,
    current: np.ndarray,
    difference: np.ndarray,
    full_score: np.ndarray,
    clicks: list[dict[str, Any]],
    regions: list[dict[str, Any]],
    pairs: list[tuple[int, int, int]],
    bounds: tuple[int, int, int, int],
    frame: dict[str, str],
    args: argparse.Namespace,
    *,
    reference_label: str = "blind human click",
    reference_prefix: str = "H",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Rectangle

    matched_clicks = {manual_index for manual_index, _, _ in pairs}
    matched_regions = {model_index for _, model_index, _ in pairs}
    low, high = display_limits(current)
    figure, axes = plt.subplots(
        1, 3, figsize=(17, 6.2), constrained_layout=True
    )
    axes[0].imshow(current, cmap="gray", origin="upper", vmin=low, vmax=high)
    axes[0].set_title("Current archive frame")
    axes[1].imshow(
        mad_display(difference), cmap="gray", origin="upper", vmin=0, vmax=1
    )
    axes[1].set_title("MAD-normalized current − previous")
    score_image = axes[2].imshow(
        full_score, cmap="magma", origin="upper", vmin=0, vmax=1
    )
    axes[2].set_title("Smoothed model score")
    figure.colorbar(score_image, ax=axes[2], fraction=0.046, pad=0.04)

    half = args.support_size / 2
    for axis in axes:
        for model_index, region in enumerate(regions):
            matched = model_index in matched_regions
            color = "#00E676" if matched else "#FF9800"
            axis.contour(
                region["mask"].astype(float),
                levels=[0.5],
                colors=[color],
                linewidths=2.0 if matched else 1.5,
                linestyles="solid" if matched else "dashed",
            )
            axis.scatter(
                [region["centroid_x"]],
                [region["centroid_y"]],
                marker="D",
                s=35,
                facecolors="none",
                edgecolors=color,
                linewidths=1.4,
            )
        for click_index, click in enumerate(clicks):
            matched = click_index in matched_clicks
            color = "#00E5FF" if matched else "#FF1744"
            axis.add_patch(
                Rectangle(
                    (
                        float(click["centroid_x"]) - half,
                        float(click["centroid_y"]) - half,
                    ),
                    args.support_size,
                    args.support_size,
                    fill=False,
                    edgecolor=color,
                    linewidth=1.2,
                    linestyle="-" if matched else "--",
                    alpha=0.85,
                )
            )
            scatter_options = {
                "marker": "o" if matched else "x",
                "s": 75,
                "linewidths": 2,
                "zorder": 5,
            }
            if matched:
                scatter_options.update(
                    {"facecolors": "none", "edgecolors": color}
                )
            else:
                scatter_options["color"] = color
            axis.scatter(
                [click["centroid_x"]],
                [click["centroid_y"]],
                **scatter_options,
            )
            axis.text(
                float(click["centroid_x"]) + 4,
                float(click["centroid_y"]) - 4,
                f"{reference_prefix}{click_index + 1}",
                color="white",
                fontsize=7,
                weight="bold",
                bbox={
                    "facecolor": color,
                    "alpha": 0.8,
                    "edgecolor": "none",
                    "pad": 1,
                },
                zorder=6,
            )
        axis.add_patch(
            Circle(
                (args.roi_center_x, args.roi_center_y),
                args.roi_radius,
                fill=False,
                edgecolor="white",
                linewidth=1.0,
                linestyle=":",
            )
        )
        apply_bounds(axis, bounds)

    unmatched_clicks = len(clicks) - len(pairs)
    classification = "MATCHED" if unmatched_clicks == 0 else "UNMATCHED"
    figure.suptitle(
        f"{classification} | order {frame['review_order']} | "
        f"{frame['frame_id']} | {frame['timestamp']}\n"
        f"{reference_label.title()}: {len(clicks)} total | "
        f"{len(pairs)} matched | {unmatched_clicks} unmatched\n"
        f"Model components: {len(regions)} total | {len(pairs)} matched | "
        f"{len(regions) - len(pairs)} unmatched"
    )
    figure.legend(
        handles=[
            Line2D(
                [], [], marker="o", linestyle="None", markerfacecolor="none",
                markeredgecolor="#00E5FF", label=f"matched {reference_label}",
            ),
            Line2D(
                [], [], marker="x", linestyle="None", color="#FF1744",
                label=f"unmatched {reference_label}",
            ),
            Line2D(
                [], [], color="#00E676", linewidth=2,
                label="matched model component",
            ),
            Line2D(
                [], [], color="#FF9800", linestyle="--",
                label="unmatched model component",
            ),
        ],
        loc="lower center",
        ncol=4,
        framealpha=0.95,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{output} already exists; pass --overwrite to replace it"
            )
        shutil.rmtree(output)
    (output / "matched").mkdir(parents=True)
    (output / "unmatched").mkdir()

    completed = [
        row for row in read_csv(args.frame_review)
        if bool_value(row["review_complete"])
    ]
    completed_ids = {row["blind_frame_id"] for row in completed}
    frame_review = {row["blind_frame_id"]: row for row in completed}

    reviewer_rows = read_csv(args.reviewer_manifest)
    reviewer_by_blind: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in reviewer_rows:
        if row["blind_frame_id"] in completed_ids:
            reviewer_by_blind[row["blind_frame_id"]].append(row)

    key_rows = read_csv(args.randomization_key)
    frame_key: dict[str, dict[str, str]] = {}
    for row in key_rows:
        frame_key.setdefault(row["blind_frame_id"], row)

    clicks_by_blind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_csv(args.blind_clicks):
        if (
            row["blind_frame_id"] in completed_ids
            and row["phase"] == "blind_discovery"
        ):
            clicks_by_blind[row["blind_frame_id"]].append(
                {
                    "click_id": row["click_id"],
                    "centroid_x": float(row["x"]),
                    "centroid_y": float(row["y"]),
                }
            )

    inference = {
        row["frame_id"]: row for row in read_csv(args.inference_manifest)
    }
    expected_components: dict[str, set[str]] = defaultdict(set)
    for row in read_csv(args.model_components):
        expected_components[row["frame_id"]].add(row["frame_detection_id"])

    frame_rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []
    unmatched_click_rows: list[dict[str, Any]] = []
    unmatched_model_rows: list[dict[str, Any]] = []
    unavailable_rows: list[dict[str, Any]] = []

    for number, blind_id in enumerate(
        sorted(completed_ids, key=lambda value: int(frame_review[value]["review_order"])),
        1,
    ):
        key = frame_key[blind_id]
        frame_id = key["frame_id"]
        manifest = inference[frame_id]
        review_manifest = reviewer_by_blind[blind_id][0]
        order = int(frame_review[blind_id]["review_order"])
        if not manifest["inference_status"].startswith("created"):
            unavailable_rows.append(
                {
                    "review_order": order,
                    "blind_frame_id": blind_id,
                    "frame_id": frame_id,
                    "timestamp": key["timestamp"],
                    "reason": manifest.get("exclusion_reason", "")
                    or manifest["inference_status"],
                }
            )
            continue

        current, unrotated_shape = load_rotated(
            review_manifest["source_filename"]
        )
        previous, previous_shape = load_rotated(
            review_manifest["previous_source_filename"]
        )
        if previous_shape != unrotated_shape:
            raise ValueError(f"image-shape mismatch for {frame_id}")
        difference = current - previous
        regions, full_score, bounds = build_regions(
            frame_id,
            manifest["score_cache_path"],
            unrotated_shape,
            current.shape,
            args,
        )
        actual_ids = {
            region["frame_detection_id"] for region in regions
        }
        if actual_ids != expected_components[frame_id]:
            raise ValueError(
                f"reconstructed model components differ for {frame_id}: "
                f"{len(actual_ids)} reconstructed versus "
                f"{len(expected_components[frame_id])} cataloged"
            )

        clicks = clicks_by_blind[blind_id]
        pairs = maximum_cardinality_pairs(
            clicks, regions, args.support_size // 2
        )
        matched_clicks = {click_index for click_index, _, _ in pairs}
        matched_regions = {region_index for _, region_index, _ in pairs}
        classification = (
            "matched" if len(matched_clicks) == len(clicks) else "unmatched"
        )
        filename = f"order_{order:03d}_{frame_id}.png"
        plot_path = output / classification / filename
        render_plot(
            plot_path,
            current,
            difference,
            full_score,
            clicks,
            regions,
            pairs,
            bounds,
            {
                "review_order": str(order),
                "frame_id": frame_id,
                "timestamp": key["timestamp"],
            },
            args,
        )

        for click_index, region_index, overlap in pairs:
            click = clicks[click_index]
            region = regions[region_index]
            distance = np.hypot(
                float(click["centroid_x"]) - float(region["centroid_x"]),
                float(click["centroid_y"]) - float(region["centroid_y"]),
            )
            match_rows.append(
                {
                    "review_order": order,
                    "blind_frame_id": blind_id,
                    "frame_id": frame_id,
                    "blind_click_id": click["click_id"],
                    "frame_detection_id": region["frame_detection_id"],
                    "support_overlap_pixels": overlap,
                    "centroid_distance_pixels": float(distance),
                }
            )
        for click_index, click in enumerate(clicks):
            if click_index not in matched_clicks:
                unmatched_click_rows.append(
                    {
                        "review_order": order,
                        "blind_frame_id": blind_id,
                        "frame_id": frame_id,
                        "blind_click_id": click["click_id"],
                        "x": click["centroid_x"],
                        "y": click["centroid_y"],
                    }
                )
        for region_index, region in enumerate(regions):
            if region_index not in matched_regions:
                unmatched_model_rows.append(
                    {
                        "review_order": order,
                        "blind_frame_id": blind_id,
                        "frame_id": frame_id,
                        "frame_detection_id": region["frame_detection_id"],
                        "centroid_x": region["centroid_x"],
                        "centroid_y": region["centroid_y"],
                        "area_pixels": region["area_pixels"],
                        "max_score": region["max_score"],
                    }
                )

        frame_rows.append(
            {
                "review_order": order,
                "blind_frame_id": blind_id,
                "frame_id": frame_id,
                "timestamp": key["timestamp"],
                "season": key["season"],
                "classification": classification,
                "blind_click_count": len(clicks),
                "model_component_count": len(regions),
                "matched_pair_count": len(pairs),
                "unmatched_blind_click_count": len(clicks) - len(pairs),
                "unmatched_model_component_count": len(regions) - len(pairs),
                "plot_path": str(plot_path.resolve()),
            }
        )
        if number % 10 == 0 or number == len(completed_ids):
            print(f"Processed {number}/{len(completed_ids)} completed frames")

    write_csv(output / "frame_comparison.csv", FRAME_FIELDS, frame_rows)
    write_csv(
        output / "blind_click_model_matches.csv", MATCH_FIELDS, match_rows
    )
    write_csv(
        output / "unmatched_blind_clicks.csv",
        UNMATCHED_CLICK_FIELDS,
        unmatched_click_rows,
    )
    write_csv(
        output / "unmatched_model_components.csv",
        UNMATCHED_MODEL_FIELDS,
        unmatched_model_rows,
    )
    write_csv(
        output / "inference_unavailable.csv",
        UNAVAILABLE_FIELDS,
        unavailable_rows,
    )

    matched_frames = sum(
        row["classification"] == "matched" for row in frame_rows
    )
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classification_rule": (
            "matched iff every blind human click has a one-to-one retained "
            "model component overlapping its 41x41 support"
        ),
        "model_definition": {
            "score_threshold_strictly_greater_than": args.threshold,
            "minimum_preclip_area_pixels": args.minimum_area,
            "maximum_preclip_eccentricity": args.maximum_eccentricity,
            "roi_radius_pixels": args.roi_radius,
            "roi_handling": "clip after preclip morphology filters",
        },
        "completed_review_frames": len(completed),
        "model_evaluable_frames": len(frame_rows),
        "model_inference_unavailable_frames": len(unavailable_rows),
        "matched_frames": matched_frames,
        "unmatched_frames": len(frame_rows) - matched_frames,
        "blind_clicks": sum(row["blind_click_count"] for row in frame_rows),
        "model_components": sum(
            row["model_component_count"] for row in frame_rows
        ),
        "matched_pairs": len(match_rows),
        "unmatched_blind_clicks": len(unmatched_click_rows),
        "unmatched_model_components": len(unmatched_model_rows),
        "inputs": {
            "frame_review": str(args.frame_review.resolve()),
            "blind_clicks": str(args.blind_clicks.resolve()),
            "reviewer_manifest": str(args.reviewer_manifest.resolve()),
            "randomization_key": str(args.randomization_key.resolve()),
            "inference_manifest": str(args.inference_manifest.resolve()),
            "model_components": str(args.model_components.resolve()),
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    (output / "README.md").write_text(
        "# Blind-click versus model-component validation\n\n"
        "Plots in `matched/` have a model match for every blind human click. "
        "Plots in `unmatched/` have at least one unmatched blind human click. "
        "Extra unmatched model components do not move a frame to `unmatched/`.\n\n"
        "Matching is maximum-cardinality one-to-one assignment between blind "
        "clicks and retained model components that overlap the 41×41 support "
        "centered on the click. Inference-unavailable frames are listed in "
        "`inference_unavailable.csv` and are not plotted or classified.\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
