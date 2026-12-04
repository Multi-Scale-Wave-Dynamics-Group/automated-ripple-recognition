#!/usr/bin/env python3
"""Plot original manual locations against canonical retained model components."""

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

from scripts.plot_blind_click_model_validation import (
    bool_value,
    build_regions,
    load_rotated,
    read_csv,
    render_plot,
    write_csv,
)


FRAME_FIELDS = [
    "review_order",
    "blind_frame_id",
    "frame_id",
    "timestamp",
    "season",
    "classification",
    "original_manual_location_count",
    "model_component_count",
    "matched_pair_count",
    "unmatched_original_manual_location_count",
    "unmatched_model_component_count",
    "plot_path",
]
MATCH_FIELDS = [
    "review_order",
    "blind_frame_id",
    "frame_id",
    "manual_annotation_id",
    "frame_detection_id",
    "support_overlap_pixels",
    "centroid_distance_pixels",
]
UNMATCHED_MANUAL_FIELDS = [
    "review_order",
    "blind_frame_id",
    "frame_id",
    "manual_annotation_id",
    "centroid_x",
    "centroid_y",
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
    "original_manual_location_count",
    "reason",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare original radius-150 manual locations with canonical model "
            "components and split plots by complete versus incomplete recovery."
        )
    )
    parser.add_argument("--frame-review", type=Path, required=True)
    parser.add_argument("--reviewer-manifest", type=Path, required=True)
    parser.add_argument("--randomization-key", type=Path, required=True)
    parser.add_argument("--manual-object-outcomes", type=Path, required=True)
    parser.add_argument("--inference-manifest", type=Path, required=True)
    parser.add_argument("--model-components", type=Path, required=True)
    parser.add_argument("--object-matches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--all-audit-frames",
        action="store_true",
        help=(
            "process all 462 radius-150 audit frames instead of only frames "
            "completed in the supplied frame-review table"
        ),
    )
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--minimum-area", type=int, default=100)
    parser.add_argument("--maximum-eccentricity", type=float, default=0.95)
    parser.add_argument("--roi-center-x", type=float, default=212.5)
    parser.add_argument("--roi-center-y", type=float, default=203.5)
    parser.add_argument("--roi-radius", type=float, default=150.0)
    parser.add_argument("--support-size", type=int, default=41)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def support_overlap(
    location: dict[str, Any], region: dict[str, Any], half_size: int
) -> int:
    x = int(round(float(location["centroid_x"])))
    y = int(round(float(location["centroid_y"])))
    return int(
        region["mask"][
            y - half_size : y + half_size + 1,
            x - half_size : x + half_size + 1,
        ].sum()
    )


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
    completed_by_blind = {
        row["blind_frame_id"]: row for row in completed
    }

    reviewer_rows = read_csv(args.reviewer_manifest)
    reviewer_by_blind: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in reviewer_rows:
        reviewer_by_blind[row["blind_frame_id"]].append(row)
    review_order_by_blind = {
        blind_id: int(rows[0]["review_order"])
        for blind_id, rows in reviewer_by_blind.items()
    }

    key_by_blind: dict[str, dict[str, str]] = {}
    for row in read_csv(args.randomization_key):
        key_by_blind.setdefault(row["blind_frame_id"], row)
    selected_ids = (
        set(key_by_blind) if args.all_audit_frames else set(completed_by_blind)
    )
    key_by_blind = {
        blind_id: row
        for blind_id, row in key_by_blind.items()
        if blind_id in selected_ids
    }
    if set(key_by_blind) != selected_ids:
        raise ValueError("selected frames are missing from the randomization key")
    blind_by_frame = {
        row["frame_id"]: blind_id for blind_id, row in key_by_blind.items()
    }
    selected_frames = set(blind_by_frame)

    manual_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_csv(args.manual_object_outcomes):
        if row["frame_id"] in selected_frames:
            manual_by_frame[row["frame_id"]].append(
                {
                    **row,
                    "centroid_x": float(row["centroid_x"]),
                    "centroid_y": float(row["centroid_y"]),
                }
            )
    for rows in manual_by_frame.values():
        rows.sort(key=lambda row: row["manual_annotation_id"])

    inference = {
        row["frame_id"]: row for row in read_csv(args.inference_manifest)
    }
    expected_components: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in read_csv(args.model_components):
        expected_components[row["frame_id"]][row["frame_detection_id"]] = row
    canonical_matches: dict[str, dict[str, str]] = defaultdict(dict)
    for row in read_csv(args.object_matches):
        if row["frame_id"] in selected_frames:
            canonical_matches[row["frame_id"]][
                row["manual_annotation_id"]
            ] = row["frame_detection_id"]

    frame_rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []
    unmatched_manual_rows: list[dict[str, Any]] = []
    unmatched_model_rows: list[dict[str, Any]] = []
    unavailable_rows: list[dict[str, Any]] = []

    ordered_blind_ids = sorted(
        selected_ids,
        key=lambda blind_id: review_order_by_blind[blind_id],
    )
    for number, blind_id in enumerate(ordered_blind_ids, 1):
        key = key_by_blind[blind_id]
        frame_id = key["frame_id"]
        order = review_order_by_blind[blind_id]
        locations = manual_by_frame[frame_id]
        manifest = inference[frame_id]
        if not manifest["inference_status"].startswith("created"):
            if any(bool_value(row["inference_available"]) for row in locations):
                raise ValueError(
                    f"inference availability disagrees for {frame_id}"
                )
            unavailable_rows.append(
                {
                    "review_order": order,
                    "blind_frame_id": blind_id,
                    "frame_id": frame_id,
                    "timestamp": key["timestamp"],
                    "original_manual_location_count": len(locations),
                    "reason": manifest.get("exclusion_reason", "")
                    or manifest["inference_status"],
                }
            )
            continue
        if not all(
            bool_value(row["inference_available"]) for row in locations
        ):
            raise ValueError(f"inference availability disagrees for {frame_id}")

        review_manifest = reviewer_by_blind[blind_id][0]
        current, unrotated_shape = load_rotated(
            review_manifest["source_filename"]
        )
        previous, previous_shape = load_rotated(
            review_manifest["previous_source_filename"]
        )
        if previous_shape != unrotated_shape:
            raise ValueError(f"image-shape mismatch for {frame_id}")
        regions, full_score, bounds = build_regions(
            frame_id,
            manifest["score_cache_path"],
            unrotated_shape,
            current.shape,
            args,
        )
        region_index = {
            row["frame_detection_id"]: index
            for index, row in enumerate(regions)
        }
        if set(region_index) != set(expected_components[frame_id]):
            raise ValueError(
                f"reconstructed model components differ for {frame_id}"
            )

        pairs: list[tuple[int, int, int]] = []
        for manual_index, location in enumerate(locations):
            detection_id = canonical_matches[frame_id].get(
                location["manual_annotation_id"]
            )
            if not detection_id:
                if location["object_outcome"] != "false_negative":
                    raise ValueError(
                        f"manual outcome disagrees for "
                        f"{location['manual_annotation_id']}"
                    )
                continue
            model_index = region_index[detection_id]
            overlap = support_overlap(
                location, regions[model_index], args.support_size // 2
            )
            if overlap <= 0 or location["object_outcome"] != "true_positive":
                raise ValueError(
                    f"canonical match disagrees for "
                    f"{location['manual_annotation_id']}"
                )
            pairs.append((manual_index, model_index, overlap))

        matched_manual = {manual_index for manual_index, _, _ in pairs}
        matched_model = {model_index for _, model_index, _ in pairs}
        classification = (
            "matched"
            if len(matched_manual) == len(locations)
            else "unmatched"
        )
        plot_path = (
            output
            / classification
            / f"order_{order:03d}_{frame_id}.png"
        )
        render_plot(
            plot_path,
            current,
            current - previous,
            full_score,
            locations,
            regions,
            pairs,
            bounds,
            {
                "review_order": str(order),
                "frame_id": frame_id,
                "timestamp": key["timestamp"],
            },
            args,
            reference_label="original manual location",
            reference_prefix="M",
        )

        for manual_index, model_index, overlap in pairs:
            location = locations[manual_index]
            region = regions[model_index]
            distance = np.hypot(
                float(location["centroid_x"])
                - float(region["centroid_x"]),
                float(location["centroid_y"])
                - float(region["centroid_y"]),
            )
            match_rows.append(
                {
                    "review_order": order,
                    "blind_frame_id": blind_id,
                    "frame_id": frame_id,
                    "manual_annotation_id": location[
                        "manual_annotation_id"
                    ],
                    "frame_detection_id": region["frame_detection_id"],
                    "support_overlap_pixels": overlap,
                    "centroid_distance_pixels": float(distance),
                }
            )
        for manual_index, location in enumerate(locations):
            if manual_index not in matched_manual:
                unmatched_manual_rows.append(
                    {
                        "review_order": order,
                        "blind_frame_id": blind_id,
                        "frame_id": frame_id,
                        "manual_annotation_id": location[
                            "manual_annotation_id"
                        ],
                        "centroid_x": location["centroid_x"],
                        "centroid_y": location["centroid_y"],
                    }
                )
        for model_index, region in enumerate(regions):
            if model_index not in matched_model:
                unmatched_model_rows.append(
                    {
                        "review_order": order,
                        "blind_frame_id": blind_id,
                        "frame_id": frame_id,
                        "frame_detection_id": region[
                            "frame_detection_id"
                        ],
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
                "original_manual_location_count": len(locations),
                "model_component_count": len(regions),
                "matched_pair_count": len(pairs),
                "unmatched_original_manual_location_count": (
                    len(locations) - len(pairs)
                ),
                "unmatched_model_component_count": (
                    len(regions) - len(pairs)
                ),
                "plot_path": str(plot_path.resolve()),
            }
        )
        if number % 10 == 0 or number == len(ordered_blind_ids):
            print(f"Processed {number}/{len(ordered_blind_ids)} frames")

    write_csv(output / "frame_comparison.csv", FRAME_FIELDS, frame_rows)
    write_csv(
        output / "original_manual_model_matches.csv",
        MATCH_FIELDS,
        match_rows,
    )
    write_csv(
        output / "unmatched_original_manual_locations.csv",
        UNMATCHED_MANUAL_FIELDS,
        unmatched_manual_rows,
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
        "reference_locations": (
            "original radius-150 manual-location records; no Reviewer A "
            "blind clicks are used"
        ),
        "classification_rule": (
            "matched iff every original manual location has its canonical "
            "one-to-one retained-model-component match"
        ),
        "selection": (
            "all radius-150 audit frames"
            if args.all_audit_frames
            else "completed Reviewer A frames"
        ),
        "selected_audit_frames": len(selected_ids),
        "completed_review_frames_at_generation": len(completed),
        "model_evaluable_frames": len(frame_rows),
        "model_inference_unavailable_frames": len(unavailable_rows),
        "matched_frames": matched_frames,
        "unmatched_frames": len(frame_rows) - matched_frames,
        "original_manual_locations": sum(
            row["original_manual_location_count"] for row in frame_rows
        ),
        "model_components": sum(
            row["model_component_count"] for row in frame_rows
        ),
        "matched_pairs": len(match_rows),
        "unmatched_original_manual_locations": len(
            unmatched_manual_rows
        ),
        "unmatched_model_components": len(unmatched_model_rows),
        "model_definition": {
            "score_threshold_strictly_greater_than": args.threshold,
            "minimum_preclip_area_pixels": args.minimum_area,
            "maximum_preclip_eccentricity": args.maximum_eccentricity,
            "roi_radius_pixels": args.roi_radius,
            "roi_handling": "clip after preclip morphology filters",
        },
        "inputs": {
            "frame_review": str(args.frame_review.resolve()),
            "reviewer_manifest": str(args.reviewer_manifest.resolve()),
            "randomization_key": str(args.randomization_key.resolve()),
            "manual_object_outcomes": str(
                args.manual_object_outcomes.resolve()
            ),
            "inference_manifest": str(args.inference_manifest.resolve()),
            "model_components": str(args.model_components.resolve()),
            "object_matches": str(args.object_matches.resolve()),
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    (output / "README.md").write_text(
        "# Original manual-location versus model-component validation\n\n"
        "This package does not use Reviewer A's blind GUI clicks. Its human "
        "reference is the original radius-150 manual-location cohort.\n\n"
        "Plots in `matched/` have a canonical model match for every original "
        "manual location. Plots in `unmatched/` have at least one unmatched "
        "original manual location. Extra unmatched model components do not "
        "move a frame to `unmatched/`.\n\n"
        "Matching is the canonical maximum-cardinality one-to-one assignment "
        "between original manual 41×41 supports and retained model components. "
        "Inference-unavailable frames are listed separately and are not "
        "classified.\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
