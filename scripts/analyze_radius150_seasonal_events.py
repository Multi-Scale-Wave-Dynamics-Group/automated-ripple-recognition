#!/usr/bin/env python3
"""ROI-radius seasonal frame accounting and provisional temporal event linking.

This analysis is conditional on the manually selected positive-frame cohort.
It does not estimate full-archive seasonal occurrence rates or false positives.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ripple_audit.events import link_events
from scripts.infer_timediff_contours import rle, valid_model_support


SEASONS = ("spring", "summer", "autumn", "winter")

SEASONAL_COUNTS_CAPTION = (
    "Seasonal object-, frame-, and track-level counts conditional on the selected "
    "manually positive validation cohort. Object-level quantities distinguish "
    "eligible reference annotations, retained automated candidates, and reference "
    "annotations receiving one-to-one automated assignments. Frame-level quantities "
    "show evaluable manually positive frames, frames containing retained automated "
    "components, and spatially recovered frames. Track-level quantities are outputs "
    "of the provisional temporal-linking procedure and are not exposure-normalized "
    "archive-wide seasonal occurrence rates."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-annotations", type=Path, required=True)
    parser.add_argument("--inference-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--roi-radius", type=float, default=150.0)
    parser.add_argument("--roi-center-x", type=float, default=212.5)
    parser.add_argument("--roi-center-y", type=float, default=203.5)
    parser.add_argument("--minimum-area", type=int, default=100)
    parser.add_argument("--maximum-eccentricity", type=float, default=0.95)
    parser.add_argument("--connectivity", type=int, choices=(4, 8), default=8)
    parser.add_argument("--manual-support-size", type=int, default=41)
    parser.add_argument("--patch-size", type=int, default=41)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--event-displacement-pixels", type=float, default=8.0)
    parser.add_argument("--maximum-link-gap-seconds", type=float, default=121.5)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bool_value(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float | None]:
    if total <= 0:
        return [None, None]
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
        / denominator
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def maximum_cardinality_pairs(
    marks: list[dict[str, Any]],
    regions: list[dict[str, Any]],
    half_size: int,
) -> list[tuple[int, int, int]]:
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    overlap = np.zeros((len(marks), len(regions)), dtype=int)
    for manual_index, mark in enumerate(marks):
        x = int(round(float(mark["centroid_x"])))
        y = int(round(float(mark["centroid_y"])))
        for model_index, region in enumerate(regions):
            overlap[manual_index, model_index] = int(
                region["mask"][y - half_size : y + half_size + 1,
                               x - half_size : x + half_size + 1].sum()
            )
    if not overlap.size or not overlap.any():
        return []
    reward = np.where(overlap > 0, 1_000_000 + overlap, 0)
    manual_indices, model_indices = linear_sum_assignment(reward, maximize=True)
    return [
        (int(i), int(j), int(overlap[i, j]))
        for i, j in zip(manual_indices, model_indices)
        if overlap[i, j] > 0
    ]


def stable_detection_id(frame_id: str, mask: Any, connectivity: int, radius: float) -> str:
    digest = hashlib.sha256()
    digest.update(f"{frame_id}|{connectivity}|{radius:g}|".encode())
    digest.update(mask.tobytes())
    return f"r{radius:g}_detection_" + digest.hexdigest()[:16]


def median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def grouped_link(
    detections: list[dict[str, Any]],
    *,
    id_field: str,
    prefix: str,
    displacement: float,
    maximum_gap_minutes: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_night: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in detections:
        by_night[str(row["night_id"])].append(row)
    all_events: list[dict[str, Any]] = []
    all_members: list[dict[str, Any]] = []
    for night in sorted(by_night):
        events, members = link_events(
            by_night[night],
            id_field=id_field,
            prefix=prefix,
            cadence_minutes=2.0,
            maximum_missing_frames=0,
            maximum_displacement=displacement,
            minimum_frame_count=1,
            maximum_link_gap_minutes=maximum_gap_minutes,
        )
        all_events.extend(events)
        all_members.extend(members)
    return all_events, all_members


def maximum_cardinality_event_pairs(
    object_matches: list[dict[str, Any]],
    manual_members: list[dict[str, Any]],
    model_members: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Match manual and model event tracks one-to-one using member overlaps."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    manual_event_by_object = {
        row["manual_annotation_id"]: row["event_id"] for row in manual_members
    }
    model_event_by_object = {
        row["frame_detection_id"]: row["event_id"] for row in model_members
    }
    evidence: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    overlap_pixels: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    for row in object_matches:
        pair = (
            manual_event_by_object[row["manual_annotation_id"]],
            model_event_by_object[row["frame_detection_id"]],
        )
        evidence[row["season"]][pair] += 1
        overlap_pixels[row["season"]][pair] += int(row["support_overlap_pixels"])

    matched: list[dict[str, Any]] = []
    for season in SEASONS:
        pairs = evidence[season]
        manual_ids = sorted({manual_id for manual_id, _ in pairs})
        model_ids = sorted({model_id for _, model_id in pairs})
        if not manual_ids or not model_ids:
            continue
        manual_index = {event_id: index for index, event_id in enumerate(manual_ids)}
        model_index = {event_id: index for index, event_id in enumerate(model_ids)}
        reward = np.zeros((len(manual_ids), len(model_ids)), dtype=np.int64)
        for pair, count in pairs.items():
            reward[manual_index[pair[0]], model_index[pair[1]]] = 1_000_000 + count
        manual_rows, model_rows = linear_sum_assignment(reward, maximize=True)
        for manual_row, model_row in zip(manual_rows, model_rows):
            if reward[manual_row, model_row] <= 0:
                continue
            pair = (manual_ids[manual_row], model_ids[model_row])
            matched.append(
                {
                    "season": season,
                    "manual_event_id": pair[0],
                    "model_event_id": pair[1],
                    "overlapping_member_pairs": evidence[season][pair],
                    "total_support_overlap_pixels": overlap_pixels[season][pair],
                    "assignment": "maximum_cardinality_one_to_one_event_overlap",
                }
            )
    return matched


def make_figure(frame_rows: list[dict[str, Any]], event_rows: list[dict[str, Any]],
                output: Path, roi_radius: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    try:
        from .manuscript_figure_style import (
            ANNOTATION_SIZE,
            AUTOMATED_ORANGE,
            FIGURE_SIZE,
            OVERLAP_GREEN,
            REFERENCE_BLUE,
            bar_style,
            configure_manuscript_style,
            grouped_bar_width,
            legend_style,
            save_manuscript_figure,
            style_axis,
        )
    except ImportError:  # Direct execution of this script.
        from manuscript_figure_style import (
            ANNOTATION_SIZE,
            AUTOMATED_ORANGE,
            FIGURE_SIZE,
            OVERLAP_GREEN,
            REFERENCE_BLUE,
            bar_style,
            configure_manuscript_style,
            grouped_bar_width,
            legend_style,
            save_manuscript_figure,
            style_axis,
        )

    configure_manuscript_style()

    x = np.arange(len(SEASONS))
    width = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2), constrained_layout=True)
    manual = [int(next(row for row in frame_rows if row["season"] == season)
                  ["evaluable_manual_positive_frames"]) for season in SEASONS]
    model = [int(next(row for row in frame_rows if row["season"] == season)
                 ["frames_with_any_final_model_component"]) for season in SEASONS]
    recovered = [int(next(row for row in frame_rows if row["season"] == season)
                     ["recovered_manual_positive_frames"]) for season in SEASONS]
    manual_bars = axes[0].bar(
        x - width, manual, width, label="Manual-positive evaluable frames",
        color="#0072B2"
    )
    model_bars = axes[0].bar(
        x, model, width, label="Frames with model component", color="#E69F00"
    )
    recovered_bars = axes[0].bar(
        x + width, recovered, width, label="Spatially recovered frames",
        color="#009E73"
    )
    for bars in (manual_bars, model_bars, recovered_bars):
        axes[0].bar_label(bars, fmt="%d", padding=3, fontsize=18)
    axes[0].set_ylim(0, 1.40 * max(manual + model + recovered))
    axes[0].set_xticks(x, [s.capitalize() for s in SEASONS])
    axes[0].set_ylabel("Number of frames")
    axes[0].set_title(f"(a) Radius-{roi_radius:g} frame accounting")
    axes[0].legend(loc="upper left", fontsize=18)
    axes[0].grid(axis="y", alpha=0.2)

    manual_events = [int(next(row for row in event_rows if row["season"] == season)
                         ["manual_event_tracks"]) for season in SEASONS]
    model_events = [int(next(row for row in event_rows if row["season"] == season)
                        ["model_event_tracks"]) for season in SEASONS]
    manual_event_bars = axes[1].bar(
        x - width / 2, manual_events, width, label="Derived manual events",
        color="#56B4E9"
    )
    model_event_bars = axes[1].bar(
        x + width / 2, model_events, width, label="Derived model events",
        color="#D55E00"
    )
    for bars in (manual_event_bars, model_event_bars):
        axes[1].bar_label(bars, fmt="%d", padding=3, fontsize=18)
    axes[1].set_ylim(0, 1.15 * max(manual_events + model_events))
    axes[1].set_xticks(x, [s.capitalize() for s in SEASONS])
    axes[1].set_ylabel("Number of provisional event tracks")
    axes[1].set_title("(b) Events linked across consecutive frames")
    axes[1].legend(fontsize=18)
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Seasonal frame and event counts in the selected manual-positive cohort",
        fontsize=20,
    )
    fig.savefig(output / "seasonal_frame_event_counts.png", dpi=220)
    fig.savefig(output / "seasonal_frame_event_counts.pdf")
    plt.close(fig)

    frame_figure, (ripple_axis, frame_axis, overlap_event_axis) = plt.subplots(
        1, 3, figsize=FIGURE_SIZE, constrained_layout=True
    )
    three_width = grouped_bar_width(3)
    frame_manual_bars = frame_axis.bar(
        x - three_width, manual, three_width,
        label="Evaluable manually positive frames",
        color=REFERENCE_BLUE,
        **bar_style(),
    )
    frame_model_bars = frame_axis.bar(
        x, model, three_width,
        label="Frames with automated component",
        color=AUTOMATED_ORANGE,
        **bar_style(),
    )
    frame_recovered_bars = frame_axis.bar(
        x + three_width, recovered, three_width,
        label="Spatially recovered frames",
        color=OVERLAP_GREEN,
        **bar_style(),
    )
    for bars in (frame_manual_bars, frame_model_bars, frame_recovered_bars):
        frame_axis.bar_label(bars, fmt="%d", padding=2, fontsize=ANNOTATION_SIZE)
    frame_axis.set_ylim(0, 1.40 * max(manual + model + recovered))
    frame_axis.set_xticks(x, [season.capitalize() for season in SEASONS])
    frame_axis.set_ylabel("Number of frames")
    frame_axis.set_title("(b) Frame-level counts")
    frame_axis.legend(loc="upper left", **legend_style())
    style_axis(frame_axis)

    manual_ripples = [
        int(next(row for row in frame_rows if row["season"] == season)
            ["eligible_manual_objects"])
        for season in SEASONS
    ]
    model_candidates = [
        int(next(row for row in frame_rows if row["season"] == season)
            ["retained_model_components"])
        for season in SEASONS
    ]
    recognized_ripples = [
        int(next(row for row in frame_rows if row["season"] == season)
            ["matched_manual_objects"])
        for season in SEASONS
    ]
    manual_ripple_bars = ripple_axis.bar(
        x - three_width, manual_ripples, three_width,
        label="Eligible reference annotations",
        color=REFERENCE_BLUE,
        **bar_style(),
    )
    candidate_bars = ripple_axis.bar(
        x, model_candidates, three_width,
        label="Retained automated candidates",
        color=AUTOMATED_ORANGE,
        **bar_style(),
    )
    recognized_bars = ripple_axis.bar(
        x + three_width, recognized_ripples, three_width,
        label="One-to-one assigned reference annotations",
        color=OVERLAP_GREEN,
        **bar_style(),
    )
    for bars in (manual_ripple_bars, candidate_bars, recognized_bars):
        ripple_axis.bar_label(bars, fmt="%d", padding=2, fontsize=ANNOTATION_SIZE)
    ripple_axis.set_ylim(
        0, 1.40 * max(manual_ripples + model_candidates + recognized_ripples)
    )
    ripple_axis.set_xticks(x, [season.capitalize() for season in SEASONS])
    ripple_axis.set_ylabel("Number of annotations or candidates")
    ripple_axis.set_title("(a) Object-level counts")
    ripple_axis.legend(loc="upper left", **legend_style())
    style_axis(ripple_axis)

    overlapped_events = [
        int(next(row for row in event_rows if row["season"] == season)
            ["overlapped_event_tracks"])
        for season in SEASONS
    ]
    manual_positive_event_bars = overlap_event_axis.bar(
        x - three_width, manual_events, three_width, label="Reference tracks",
        color=REFERENCE_BLUE,
        **bar_style(),
    )
    model_positive_event_bars = overlap_event_axis.bar(
        x, model_events, three_width, label="Automated tracks",
        color=AUTOMATED_ORANGE,
        **bar_style(),
    )
    overlapped_event_bars = overlap_event_axis.bar(
        x + three_width, overlapped_events, three_width,
        label="One-to-one overlapping\nreference–automated tracks",
        color=OVERLAP_GREEN,
        **bar_style(),
    )
    for bars in (
        manual_positive_event_bars, model_positive_event_bars,
        overlapped_event_bars
    ):
        overlap_event_axis.bar_label(
            bars, fmt="%d", padding=2, fontsize=ANNOTATION_SIZE
        )
    overlap_event_axis.set_ylim(
        0, 1.40 * max(manual_events + model_events + overlapped_events)
    )
    overlap_event_axis.set_xticks(
        x, [season.capitalize() for season in SEASONS]
    )
    overlap_event_axis.set_ylabel("Number of provisionally linked tracks")
    overlap_event_axis.set_title("(c) Track-level counts")
    overlap_event_axis.legend(loc="upper left", **legend_style())
    style_axis(overlap_event_axis)
    frame_figure.suptitle(
        "Seasonal counts by analysis level"
    )
    save_manuscript_figure(frame_figure, output, "seasonal_frame_counts")
    plt.close(frame_figure)
    (output / "seasonal_frame_counts_caption.txt").write_text(
        SEASONAL_COUNTS_CAPTION + "\n"
    )

    event_figure, (event_axis, duration_axis) = plt.subplots(
        1, 2, figsize=(16, 7.2), constrained_layout=True
    )
    standalone_manual_event_bars = event_axis.bar(
        x - width / 2, manual_events, width, label="Derived manual events",
        color="#56B4E9"
    )
    standalone_model_event_bars = event_axis.bar(
        x + width / 2, model_events, width, label="Derived model events",
        color="#D55E00"
    )
    for bars in (standalone_manual_event_bars, standalone_model_event_bars):
        event_axis.bar_label(bars, fmt="%d", padding=3, fontsize=18)
    event_axis.set_ylim(0, 1.25 * max(manual_events + model_events))
    event_axis.set_xticks(x, [season.capitalize() for season in SEASONS])
    event_axis.set_ylabel("Number of provisional event tracks")
    event_axis.set_title("(a) Total unique event tracks", fontsize=20)
    event_axis.legend(loc="upper left", fontsize=18)
    event_axis.grid(axis="y", alpha=0.2)

    manual_single = [
        int(next(row for row in event_rows if row["season"] == season)
            ["manual_single_frame_events"])
        for season in SEASONS
    ]
    manual_multi = [
        int(next(row for row in event_rows if row["season"] == season)
            ["manual_multiframe_events"])
        for season in SEASONS
    ]
    model_single = [
        int(next(row for row in event_rows if row["season"] == season)
            ["model_single_frame_events"])
        for season in SEASONS
    ]
    model_multi = [
        int(next(row for row in event_rows if row["season"] == season)
            ["model_multiframe_events"])
        for season in SEASONS
    ]
    category_width = 0.19
    manual_single_bars = duration_axis.bar(
        x - 1.5 * category_width, manual_single, category_width,
        label="Manual single-frame", color="#8FD3F4"
    )
    manual_multi_bars = duration_axis.bar(
        x - 0.5 * category_width, manual_multi, category_width,
        label="Manual multi-frame", color="#0072B2"
    )
    model_single_bars = duration_axis.bar(
        x + 0.5 * category_width, model_single, category_width,
        label="Model single-frame", color="#F6BD60"
    )
    model_multi_bars = duration_axis.bar(
        x + 1.5 * category_width, model_multi, category_width,
        label="Model multi-frame", color="#D55E00"
    )
    for bars in (
        manual_single_bars, manual_multi_bars, model_single_bars, model_multi_bars
    ):
        duration_axis.bar_label(bars, fmt="%d", padding=3, fontsize=18)
    duration_axis.set_ylim(
        0, 1.40 * max(manual_single + manual_multi + model_single + model_multi)
    )
    duration_axis.set_xticks(x, [season.capitalize() for season in SEASONS])
    duration_axis.set_ylabel("Number of unique event tracks")
    duration_axis.set_title("(b) Single-frame and multi-frame events", fontsize=20)
    duration_axis.legend(loc="upper left", fontsize=18)
    duration_axis.grid(axis="y", alpha=0.2)
    event_figure.suptitle(
        "Seasonal event comparison: unique track requires ≤10-pixel "
        "displacement between consecutive frames",
        fontsize=20,
    )
    event_figure.savefig(output / "seasonal_event_counts.png", dpi=220)
    event_figure.savefig(output / "seasonal_event_counts.pdf")
    plt.close(event_figure)


def main() -> None:
    args = parse_args()
    if args.manual_support_size % 2 != 1:
        raise ValueError("manual support size must be odd")
    import numpy as np
    from scipy.ndimage import binary_dilation
    from scipy.stats import chi2_contingency
    from skimage.measure import label, regionprops

    from ripple_rebuttal.manual_validation import smooth_hamming

    manual = read_csv(args.manual_annotations)
    manifests = read_csv(args.inference_manifest)
    frame_manifest = {row["frame_id"]: row for row in manifests}
    by_manual: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manual:
        by_manual[row["frame_id"]].append(row)

    height = int(manual[0]["image_height"])
    width = int(manual[0]["image_width"])
    if (height, width) != (408, 426):
        raise ValueError(f"unexpected image shape {(height, width)}")
    yy, xx = np.indices((height, width))
    roi = (
        (xx - args.roi_center_x) ** 2
        + (yy - args.roi_center_y) ** 2
        <= args.roi_radius**2
    )
    valid_support, _, crop_bounds = valid_model_support((height, width), (height, width))
    support_edge = valid_support & binary_dilation(
        ~valid_support, structure=np.ones((3, 3), dtype=bool)
    )
    half = args.manual_support_size // 2
    connectivity = 2 if args.connectivity == 8 else 1

    eligible_by_frame: dict[str, list[dict[str, str]]] = {}
    for frame_id, marks in by_manual.items():
        eligible = []
        for mark in marks:
            x = int(round(float(mark["centroid_x"])))
            y = int(round(float(mark["centroid_y"])))
            xmin, xmax = x - half, x + half
            ymin, ymax = y - half, y + half
            if (
                0 <= xmin <= xmax < width
                and 0 <= ymin <= ymax < height
                and bool(roi[ymin, xmin])
                and bool(roi[ymin, xmax])
                and bool(roi[ymax, xmin])
                and bool(roi[ymax, xmax])
            ):
                eligible.append(mark)
        if eligible:
            eligible_by_frame[frame_id] = eligible

    frame_outputs: list[dict[str, Any]] = []
    model_detections: list[dict[str, Any]] = []
    manual_detections: list[dict[str, Any]] = []
    object_matches: list[dict[str, Any]] = []

    for frame_id in sorted(eligible_by_frame):
        marks = eligible_by_frame[frame_id]
        manifest = frame_manifest[frame_id]
        available = manifest["inference_status"].startswith("created")
        season = marks[0]["season"]
        regions: list[dict[str, Any]] = []
        pairs: list[tuple[int, int, int]] = []
        if available:
            with np.load(manifest["score_cache_path"]) as stored:
                score_grid = stored["score_grid"]
            full_score = smooth_hamming(
                score_grid, height, width, args.patch_size, args.stride
            )
            labels = label(full_score > args.threshold, connectivity=connectivity)
            for region in regionprops(labels, intensity_image=full_score):
                mask = labels == region.label
                if np.any(mask & ~valid_support) or np.any(mask & support_edge):
                    continue
                if region.area < args.minimum_area:
                    continue
                if region.eccentricity > args.maximum_eccentricity:
                    continue
                preclip_area = int(region.area)
                preclip_eccentricity = float(region.eccentricity)
                mask = mask & roi
                if not np.any(mask):
                    continue
                values = full_score[mask]
                weights = full_score * mask
                total = float(weights.sum())
                rows, columns = np.nonzero(mask)
                detection_id = stable_detection_id(
                    frame_id, mask, args.connectivity, args.roi_radius
                )
                regions.append(
                    {
                        "frame_detection_id": detection_id,
                        "frame_id": frame_id,
                        "timestamp": manifest["timestamp"],
                        "night_id": manifest["observing_night"],
                        "observing_night": manifest["observing_night"],
                        "season": season,
                        "centroid_x": float((xx * weights).sum() / total),
                        "centroid_y": float((yy * weights).sum() / total),
                        "bbox_xmin": int(columns.min()),
                        "bbox_ymin": int(rows.min()),
                        "bbox_xmax": int(columns.max()) + 1,
                        "bbox_ymax": int(rows.max()) + 1,
                        "area_pixels": int(mask.sum()),
                        "preclip_area_pixels": preclip_area,
                        "eccentricity": preclip_eccentricity,
                        "max_score": float(values.max()),
                        "mean_score": float(values.mean()),
                        "mask": mask,
                    }
                )
            pairs = maximum_cardinality_pairs(marks, regions, half)

        matched_manual = {i for i, _, _ in pairs}
        matched_model = {j for _, j, _ in pairs}
        for index, mark in enumerate(marks):
            manual_detections.append(
                {
                    "manual_annotation_id": mark["manual_annotation_id"],
                    "frame_id": frame_id,
                    "timestamp": mark["timestamp"],
                    "night_id": mark["observing_night"],
                    "observing_night": mark["observing_night"],
                    "season": season,
                    "centroid_x": mark["centroid_x"],
                    "centroid_y": mark["centroid_y"],
                    "inference_available": available,
                    "object_outcome": (
                        "true_positive" if index in matched_manual
                        else "false_negative" if available else "unavailable"
                    ),
                }
            )
        for index, region in enumerate(regions):
            region["object_outcome"] = (
                "matched" if index in matched_model else "unadjudicated_candidate"
            )
            model_detections.append(region)
        for manual_index, model_index, pixels in pairs:
            object_matches.append(
                {
                    "frame_id": frame_id,
                    "timestamp": manifest["timestamp"],
                    "season": season,
                    "manual_annotation_id": marks[manual_index]["manual_annotation_id"],
                    "frame_detection_id": regions[model_index]["frame_detection_id"],
                    "support_overlap_pixels": pixels,
                    "assignment": "maximum_cardinality_one_to_one",
                }
            )
        frame_outputs.append(
            {
                "frame_id": frame_id,
                "timestamp": manifest["timestamp"],
                "observing_night": manifest["observing_night"],
                "season": season,
                "inference_available": available,
                "eligible_manual_objects": len(marks),
                "retained_model_components": len(regions) if available else "",
                "matched_object_pairs": len(pairs) if available else "",
                "frame_has_any_final_model_component": bool(regions) if available else "",
                "frame_recovered": bool(pairs) if available else "",
                "frame_outcome": (
                    "true_positive" if pairs
                    else "false_negative" if available else "unavailable"
                ),
            }
        )

    evaluable_manual = [row for row in manual_detections if bool_value(row["inference_available"])]
    manual_events, manual_members = grouped_link(
        evaluable_manual,
        id_field="manual_annotation_id",
        prefix=f"manual_event_r{args.roi_radius:g}",
        displacement=args.event_displacement_pixels,
        maximum_gap_minutes=args.maximum_link_gap_seconds / 60,
    )
    public_model = [
        {key: value for key, value in row.items() if key != "mask"}
        for row in model_detections
    ]
    model_events, model_members = grouped_link(
        public_model,
        id_field="frame_detection_id",
        prefix=f"model_event_r{args.roi_radius:g}",
        displacement=args.event_displacement_pixels,
        maximum_gap_minutes=args.maximum_link_gap_seconds / 60,
    )
    event_matches = maximum_cardinality_event_pairs(
        object_matches, manual_members, model_members
    )

    source_frame_seasons = {
        frame_id: marks[0]["season"] for frame_id, marks in by_manual.items()
    }
    source_frame_counts = Counter(source_frame_seasons.values())
    eligible_frame_counts = Counter(row["season"] for row in frame_outputs)
    manual_event_counts = Counter(row["season"] for row in manual_events)
    model_event_counts = Counter(row["season"] for row in model_events)
    overlapped_event_counts = Counter(row["season"] for row in event_matches)

    seasonal_frames: list[dict[str, Any]] = []
    contingency = []
    for season in SEASONS:
        rows = [row for row in frame_outputs if row["season"] == season]
        evaluated = [row for row in rows if bool_value(row["inference_available"])]
        recovered = [row for row in evaluated if bool_value(row["frame_recovered"])]
        any_model = [
            row for row in evaluated
            if bool_value(row["frame_has_any_final_model_component"])
        ]
        season_manual = [
            row for row in evaluable_manual if row["season"] == season
        ]
        season_model = [row for row in public_model if row["season"] == season]
        matched_manual = sum(row["object_outcome"] == "true_positive" for row in season_manual)
        matched_model = sum(row["object_outcome"] == "matched" for row in season_model)
        interval = wilson(len(recovered), len(evaluated))
        object_interval = wilson(matched_manual, len(season_manual))
        seasonal_frames.append(
            {
                "season": season,
                "selected_manual_positive_frames": source_frame_counts[season],
                "roi_eligible_manual_positive_frames": eligible_frame_counts[season],
                "evaluable_manual_positive_frames": len(evaluated),
                "unavailable_manual_positive_frames": len(rows) - len(evaluated),
                "frames_with_any_final_model_component": len(any_model),
                "recovered_manual_positive_frames": len(recovered),
                "missed_manual_positive_frames": len(evaluated) - len(recovered),
                "frame_recovery": len(recovered) / len(evaluated) if evaluated else None,
                "frame_recovery_wilson95_low": interval[0],
                "frame_recovery_wilson95_high": interval[1],
                "eligible_manual_objects": len(season_manual),
                "matched_manual_objects": matched_manual,
                "manual_object_recall": (
                    matched_manual / len(season_manual) if season_manual else None
                ),
                "manual_object_recall_wilson95_low": object_interval[0],
                "manual_object_recall_wilson95_high": object_interval[1],
                "retained_model_components": len(season_model),
                "matched_model_components": matched_model,
                "unmatched_model_candidates": len(season_model) - matched_model,
            }
        )
        if evaluated:
            contingency.append([len(recovered), len(evaluated) - len(recovered)])

    chi2 = None
    if len(contingency) >= 2 and all(sum(row) > 0 for row in contingency):
        statistic, pvalue, dof, expected = chi2_contingency(contingency)
        chi2 = {
            "test": "Pearson chi-square test of equal frame-recovery proportions by season",
            "statistic": float(statistic),
            "degrees_of_freedom": int(dof),
            "p_value": float(pvalue),
            "minimum_expected_cell_count": float(expected.min()),
            "asymptotic_expected_count_assumption_satisfied": bool(expected.min() >= 5),
            "interpretation": (
                "exploratory only; adjacent frames are correlated and the asymptotic "
                "test is invalid when any expected cell count is below 5"
            ),
        }

    seasonal_events: list[dict[str, Any]] = []
    for season in SEASONS:
        manual_group = [row for row in manual_events if row["season"] == season]
        model_group = [row for row in model_events if row["season"] == season]
        evaluable_frames = int(
            next(row for row in seasonal_frames if row["season"] == season)
            ["evaluable_manual_positive_frames"]
        )
        seasonal_events.append(
            {
                "season": season,
                "evaluable_manual_positive_frames": evaluable_frames,
                "manual_event_tracks": manual_event_counts[season],
                "manual_single_frame_events": sum(
                    int(row["number_frames"]) == 1 for row in manual_group
                ),
                "manual_multiframe_events": sum(
                    int(row["number_frames"]) > 1 for row in manual_group
                ),
                "manual_event_member_detections": sum(
                    int(row["number_frames"]) for row in manual_group
                ),
                "manual_median_frames_per_event": median_or_none(
                    [float(row["number_frames"]) for row in manual_group]
                ),
                "manual_median_duration_minutes": median_or_none(
                    [float(row["duration_minutes"]) for row in manual_group]
                ),
                "manual_events_per_100_evaluable_frames": (
                    100 * len(manual_group) / evaluable_frames
                    if evaluable_frames else None
                ),
                "manual_multiframe_event_fraction": (
                    sum(int(row["number_frames"]) > 1 for row in manual_group)
                    / len(manual_group) if manual_group else None
                ),
                "model_event_tracks": model_event_counts[season],
                "overlapped_event_tracks": overlapped_event_counts[season],
                "model_single_frame_events": sum(
                    int(row["number_frames"]) == 1 for row in model_group
                ),
                "model_multiframe_events": sum(
                    int(row["number_frames"]) > 1 for row in model_group
                ),
                "model_event_member_detections": sum(
                    int(row["number_frames"]) for row in model_group
                ),
                "model_median_frames_per_event": median_or_none(
                    [float(row["number_frames"]) for row in model_group]
                ),
                "model_median_duration_minutes": median_or_none(
                    [float(row["duration_minutes"]) for row in model_group]
                ),
                "model_events_per_100_evaluable_frames": (
                    100 * len(model_group) / evaluable_frames
                    if evaluable_frames else None
                ),
                "model_multiframe_event_fraction": (
                    sum(int(row["number_frames"]) > 1 for row in model_group)
                    / len(model_group) if model_group else None
                ),
            }
        )

    event_sensitivity: list[dict[str, Any]] = []
    displacement_gates = sorted(set([args.event_displacement_pixels, 12.0, 20.0]))
    for displacement in displacement_gates:
        sensitivity_manual, _ = grouped_link(
            evaluable_manual,
            id_field="manual_annotation_id",
            prefix=f"manual_event_r{args.roi_radius:g}_d{displacement:g}",
            displacement=displacement,
            maximum_gap_minutes=args.maximum_link_gap_seconds / 60,
        )
        sensitivity_model, _ = grouped_link(
            public_model,
            id_field="frame_detection_id",
            prefix=f"model_event_r{args.roi_radius:g}_d{displacement:g}",
            displacement=displacement,
            maximum_gap_minutes=args.maximum_link_gap_seconds / 60,
        )
        for season in ("overall", *SEASONS):
            manual_group = (
                sensitivity_manual if season == "overall"
                else [row for row in sensitivity_manual if row["season"] == season]
            )
            model_group = (
                sensitivity_model if season == "overall"
                else [row for row in sensitivity_model if row["season"] == season]
            )
            event_sensitivity.append(
                {
                    "maximum_displacement_pixels": displacement,
                    "season": season,
                    "manual_event_tracks": len(manual_group),
                    "manual_multiframe_events": sum(
                        int(row["number_frames"]) > 1 for row in manual_group
                    ),
                    "model_event_tracks": len(model_group),
                    "model_multiframe_events": sum(
                        int(row["number_frames"]) > 1 for row in model_group
                    ),
                }
            )

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "frame_level_outcomes.csv", frame_outputs)
    write_csv(output / "manual_object_outcomes.csv", manual_detections)
    write_csv(output / "model_component_outcomes.csv", public_model)
    write_csv(output / "one_to_one_object_matches.csv", object_matches)
    write_csv(output / "one_to_one_event_matches.csv", event_matches)
    write_csv(output / "seasonal_frame_summary.csv", seasonal_frames)
    write_csv(output / "manual_events.csv", manual_events)
    write_csv(output / "manual_event_members.csv", manual_members)
    write_csv(output / "model_events.csv", model_events)
    write_csv(output / "model_event_members.csv", model_members)
    write_csv(output / "seasonal_event_summary.csv", seasonal_events)
    write_csv(output / "event_link_displacement_sensitivity.csv", event_sensitivity)

    make_figure(seasonal_frames, seasonal_events, output, args.roi_radius)
    summary = {
        "status": f"COMPLETE_RADIUS{args.roi_radius:g}_SEASONAL_EVENT_DEVELOPMENT_ANALYSIS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "threshold_rule": f"interpolated_Hamming_smoothed_score > {args.threshold}",
            "roi": {
                "center_xy": [args.roi_center_x, args.roi_center_y],
                "radius_pixels": args.roi_radius,
                "handling": "clip_after_preclip_morphology_filters",
            },
            "minimum_preclip_component_area": args.minimum_area,
            "maximum_preclip_component_eccentricity": args.maximum_eccentricity,
            "connectivity": args.connectivity,
            "manual_support_size": args.manual_support_size,
            "object_assignment": "maximum-cardinality one-to-one within frame",
            "event_linking": {
                "separate_manual_and_model_tracks": True,
                "same_observing_night_required": True,
                "maximum_centroid_displacement_pixels": args.event_displacement_pixels,
                "maximum_link_gap_seconds": args.maximum_link_gap_seconds,
                "missing_frames_allowed": 0,
                "assignment": "global nearest eligible continuation per timestamp",
                "event_ids": "stable hashes of ordered member-detection IDs",
                "status": "provisional derived tracks; not curated physical event IDs",
            },
            "event_overlap_assignment": {
                "definition": "manual and model tracks share at least one one-to-one spatially overlapping member detection",
                "assignment": "maximum-cardinality one-to-one between manual and model event tracks within season",
                "purpose": "prevents split or merged tracks from inflating overlapped-event counts",
            },
        },
        "overall": {
            "selected_manual_positive_frames": len(by_manual),
            "roi_eligible_manual_positive_frames": len(frame_outputs),
            "evaluable_manual_positive_frames": sum(
                bool_value(row["inference_available"]) for row in frame_outputs
            ),
            "recovered_manual_positive_frames": sum(
                bool_value(row["frame_recovered"]) for row in frame_outputs
            ),
            "eligible_manual_objects": len(evaluable_manual),
            "matched_manual_objects": len(object_matches),
            "retained_model_components": len(public_model),
            "unmatched_model_candidates": sum(
                row["object_outcome"] != "matched" for row in public_model
            ),
            "derived_manual_events": len(manual_events),
            "derived_model_events": len(model_events),
            "overlapped_event_pairs": len(event_matches),
        },
        "seasonal_frame_summary": seasonal_frames,
        "seasonal_event_summary": seasonal_events,
        "event_link_displacement_sensitivity": event_sensitivity,
        "seasonal_frame_recovery_test": chi2,
        "inputs": {
            "manual_annotations": {
                "path": str(args.manual_annotations.resolve()),
                "sha256": sha256(args.manual_annotations),
            },
            "inference_manifest": {
                "path": str(args.inference_manifest.resolve()),
                "sha256": sha256(args.inference_manifest),
            },
        },
        "limitations": [
            "The inference manifest covers selected manually positive frames rather than complete observing nights.",
            "Seasonal counts describe cohort composition and conditional recovery, not seasonal occurrence rates or climatology.",
            "Unmatched model components are unadjudicated candidates, not false positives.",
            "Manual and model event IDs are algorithmically derived tracks, not independently curated physical event identities.",
            "Event counts are sensitive to the displacement and temporal-gap rules.",
            "Adjacent frames are correlated; the frame-level chi-square result is descriptive.",
        ],
    }
    write_json(output / "summary.json", summary)

    lines = [
        f"# Radius-{args.roi_radius:g} seasonal frame and provisional event analysis",
        "",
        f"This report uses the final processed radius-{args.roi_radius:g} detector on the selected manually positive validation cohort. It does **not** measure full-archive seasonal occurrence rates.",
        "",
        "When present, the `daily_comparison/` directory contains the corresponding observing-date counts, comparison figure, and summary statistics for these event catalogs.",
        "",
        "Standalone figures are provided as `seasonal_frame_counts.*` for frame-level, ripple-object, and overlapped-event accounting and `seasonal_event_counts.*` for provisional event-track accounting. The original combined figure is retained as `seasonal_frame_event_counts.*`.",
        "",
        "## Frame-level seasonal accounting",
        "",
        f"| Season | Selected positive frames | R{args.roi_radius:g} positive frames | Evaluable | Model-component frames | Recovered frames | Recovery (95% Wilson CI) | Manual objects matched | Model candidates unmatched |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in seasonal_frames:
        low = row["frame_recovery_wilson95_low"]
        high = row["frame_recovery_wilson95_high"]
        lines.append(
            f"| {row['season'].capitalize()} | {row['selected_manual_positive_frames']} | "
            f"{row['roi_eligible_manual_positive_frames']} | "
            f"{row['evaluable_manual_positive_frames']} | "
            f"{row['frames_with_any_final_model_component']} | "
            f"{row['recovered_manual_positive_frames']} | "
            f"{100 * row['frame_recovery']:.1f}% "
            f"({100 * low:.1f}–{100 * high:.1f}%) | "
            f"{row['matched_manual_objects']}/{row['eligible_manual_objects']} | "
            f"{row['unmatched_model_candidates']} |"
        )
    lines.extend(
        [
            "",
            f"A recovered frame contains at least one final retained component that overlaps an eligible manual 41×41 support. “Model-component frames” only requires a retained component somewhere in the radius-{args.roi_radius:g} ROI.",
            "",
            "## Provisional event tracks",
            "",
            f"Manual points and model components are linked separately within an observing night when consecutive detections are at most {args.maximum_link_gap_seconds:g} seconds and {args.event_displacement_pixels:g} pixels apart. Each event receives a stable unique ID derived from its ordered member detections.",
            "",
            "| Season | Manual events | Manual multi-frame | Manual events/100 frames | Model events | Model multi-frame | Model events/100 frames | Overlapped event pairs |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in seasonal_events:
        lines.append(
            f"| {row['season'].capitalize()} | {row['manual_event_tracks']} | "
            f"{row['manual_multiframe_events']} | "
            f"{row['manual_events_per_100_evaluable_frames']:.1f} | "
            f"{row['model_event_tracks']} | {row['model_multiframe_events']} | "
            f"{row['model_events_per_100_evaluable_frames']:.1f} | "
            f"{row['overlapped_event_tracks']} |"
        )
    lines.extend(
        [
            "",
            "### Event-link displacement sensitivity",
            "",
            "| Maximum displacement | Manual event tracks | Model event tracks |",
            "|---:|---:|---:|",
        ]
    )
    for row in event_sensitivity:
        if row["season"] == "overall":
            lines.append(
                f"| {row['maximum_displacement_pixels']:g} px | "
                f"{row['manual_event_tracks']} | {row['model_event_tracks']} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Seasonal frame recovery is a conditional detector-sensitivity comparison within the manually selected cohort.",
            "- Raw seasonal frame and event counts are not normalized by complete-night exposure and must not be interpreted as atmospheric seasonal occurrence rates.",
            "- Model-only components and derived model events remain unadjudicated candidates.",
            f"- Event tracks are provisional because the {args.event_displacement_pixels:g}-pixel continuation rule has not been independently validated as a physical ripple identity rule.",
        ]
    )
    if chi2:
        if chi2["asymptotic_expected_count_assumption_satisfied"]:
            lines.append(
                f"- The exploratory equal-recovery chi-square calculation gives "
                f"χ²={chi2['statistic']:.3f}, df={chi2['degrees_of_freedom']}, "
                f"p={chi2['p_value']:.4g}; adjacent-frame correlation still prevents "
                "an independent-frame inferential interpretation."
            )
        else:
            lines.append(
                f"- A Pearson equal-recovery calculation produced χ²={chi2['statistic']:.3f}, "
                f"but its minimum expected count is {chi2['minimum_expected_cell_count']:.2f}; "
                "the asymptotic assumption fails, so its p-value is not interpreted."
            )
    (output / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
