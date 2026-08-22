#!/usr/bin/env python3
"""Prepare blinded frame and radius-150 component review packages."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import html
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


SEASONS = ("spring", "summer", "autumn", "winter")
SEASON_MONTHS = {
    "spring": {3, 4, 5},
    "summer": {6, 7, 8},
    "autumn": {9, 10, 11},
    "winter": {12, 1, 2},
}
STAMP_PATTERN = re.compile(r"(?P<stamp>\d{12})oh_imagedata0\.nc$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-2005", type=Path, required=True)
    parser.add_argument("--development-image-manifest", type=Path, required=True)
    parser.add_argument("--inference-manifest", type=Path, required=True)
    parser.add_argument("--component-outcomes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--frames-per-season", type=int, default=120)
    parser.add_argument("--maximum-frames-per-night", type=int, default=12)
    parser.add_argument("--minimum-within-night-separation-minutes", type=float, default=10)
    parser.add_argument("--matched-control-count", type=int, default=100)
    parser.add_argument("--roi-center-x", type=float, default=212.5)
    parser.add_argument("--roi-center-y", type=float, default=203.5)
    parser.add_argument("--roi-radius", type=float, default=150)
    parser.add_argument("--candidate-crop-size", type=int, default=121)
    parser.add_argument("--skip-images", action="store_true")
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_blind_id(prefix: str, seed: int, identifier: str) -> str:
    digest = hashlib.sha256(f"{prefix}|{seed}|{identifier}".encode()).hexdigest()
    return prefix + digest[:10].upper()


def season_for_month(month: int) -> str:
    return next(name for name, months in SEASON_MONTHS.items() if month in months)


def parse_archive(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in root.rglob("*oh_imagedata0.nc"):
        match = STAMP_PATTERN.search(path.name)
        if not match:
            continue
        timestamp = datetime.strptime(match.group("stamp"), "%y%m%d%H%M%S")
        rows.append(
            {
                "frame_id": path.stem,
                "timestamp": timestamp,
                "timestamp_iso": timestamp.isoformat(),
                "observing_night": timestamp.strftime("%y%m%d"),
                "season": season_for_month(timestamp.month),
                "source_filename": str(path.resolve()),
            }
        )
    return sorted(rows, key=lambda row: (row["timestamp"], row["frame_id"]))


def add_temporal_neighbors(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["observing_night"]].append(row)
    output = []
    for night_rows in grouped.values():
        night_rows.sort(key=lambda row: row["timestamp"])
        for index, row in enumerate(night_rows):
            previous = night_rows[index - 1] if index else None
            following = night_rows[index + 1] if index + 1 < len(night_rows) else None
            previous_gap = (
                (row["timestamp"] - previous["timestamp"]).total_seconds()
                if previous else math.inf
            )
            following_gap = (
                (following["timestamp"] - row["timestamp"]).total_seconds()
                if following else math.inf
            )
            if not 118.5 <= previous_gap <= 121.5:
                continue
            if not 118.5 <= following_gap <= 121.5:
                continue
            output.append(
                {
                    **row,
                    "previous_frame_id": previous["frame_id"],
                    "previous_source_filename": previous["source_filename"],
                    "following_frame_id": following["frame_id"],
                    "following_source_filename": following["source_filename"],
                    "previous_gap_seconds": previous_gap,
                    "following_gap_seconds": following_gap,
                }
            )
    return output


def select_frame_sample(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    per_season: int,
    maximum_per_night: int,
    minimum_separation_minutes: float,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    selected = []
    minimum_seconds = minimum_separation_minutes * 60
    for season in SEASONS:
        candidates = [row for row in rows if row["season"] == season]
        rng.shuffle(candidates)
        night_counts: Counter[str] = Counter()
        chosen_times: dict[str, list[datetime]] = defaultdict(list)
        season_selected = []
        for row in candidates:
            night = row["observing_night"]
            if night_counts[night] >= maximum_per_night:
                continue
            if any(
                abs((row["timestamp"] - value).total_seconds()) < minimum_seconds
                for value in chosen_times[night]
            ):
                continue
            season_selected.append(row)
            chosen_times[night].append(row["timestamp"])
            night_counts[night] += 1
            if len(season_selected) == per_season:
                break
        if len(season_selected) != per_season:
            raise RuntimeError(
                f"could select only {len(season_selected)}/{per_season} {season} frames"
            )
        selected.extend(season_selected)
    return selected


def development_index(path: Path) -> tuple[dict[str, dict[str, str]], dict[str, list[dict[str, str]]]]:
    rows = read_csv(path)
    by_id = {row["image_id"]: row for row in rows}
    by_night: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_night[row["observing_night_id"]].append(row)
    for night_rows in by_night.values():
        night_rows.sort(key=lambda row: row["timestamp"])
    return by_id, by_night


def candidate_context(
    frame_id: str,
    by_id: dict[str, dict[str, str]],
    by_night: dict[str, list[dict[str, str]]],
) -> dict[str, str]:
    current = by_id[frame_id]
    night_rows = by_night[current["observing_night_id"]]
    index = next(i for i, row in enumerate(night_rows) if row["image_id"] == frame_id)
    previous = night_rows[index - 1] if index else None
    following = night_rows[index + 1] if index + 1 < len(night_rows) else None
    if previous is None:
        raise RuntimeError(f"candidate frame {frame_id} has no predecessor")
    return {
        "current_source_filename": current["source_filename"],
        "previous_frame_id": previous["image_id"],
        "previous_source_filename": previous["source_filename"],
        "following_frame_id": following["image_id"] if following else "",
        "following_source_filename": following["source_filename"] if following else "",
    }


@lru_cache(maxsize=48)
def load_unrotated(path_string: str):
    import numpy as np
    import xarray as xr

    with xr.open_dataset(Path(path_string), engine="netcdf4") as dataset:
        return np.squeeze(dataset["IMAGEDATA0"].values).astype(float)


def rotated_raw(path_string: str):
    from scipy.ndimage import rotate

    return rotate(load_unrotated(path_string), 90, reshape=False)


def rotated_difference(current_path: str, previous_path: str):
    from scipy.ndimage import rotate

    return rotate(
        load_unrotated(current_path) - load_unrotated(previous_path),
        90,
        reshape=False,
    )


def normalized_difference(current_path: str, previous_path: str):
    from scripts.mark_manual_locations import mad_display

    return mad_display(rotated_difference(current_path, previous_path))


def display_limits(array) -> tuple[float, float]:
    import numpy as np

    finite = array[np.isfinite(array)]
    if not finite.size:
        return 0.0, 1.0
    low, high = np.percentile(finite, [1, 99])
    if high <= low:
        high = low + 1
    return float(low), float(high)


def crop(array, center_x: float, center_y: float, size: int):
    import numpy as np

    half = size // 2
    x = int(round(center_x))
    y = int(round(center_y))
    output = np.full((size, size), np.nan, dtype=float)
    x0, x1 = max(0, x - half), min(array.shape[1], x + half + 1)
    y0, y1 = max(0, y - half), min(array.shape[0], y + half + 1)
    ox0, oy0 = x0 - (x - half), y0 - (y - half)
    output[oy0 : oy0 + (y1 - y0), ox0 : ox0 + (x1 - x0)] = array[y0:y1, x0:x1]
    return output


def render_frame_case(row: dict[str, Any], output: Path, center_x: float,
                      center_y: float, radius: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    previous = rotated_raw(row["previous_source_filename"])
    current = rotated_raw(row["source_filename"])
    following = rotated_raw(row["following_source_filename"])
    backward = normalized_difference(
        row["source_filename"], row["previous_source_filename"]
    )
    forward = normalized_difference(
        row["following_source_filename"], row["source_filename"]
    )
    arrays = [previous, current, following, backward, forward]
    titles = [
        "Previous source IMAGEDATA0",
        "Target source IMAGEDATA0",
        "Following source IMAGEDATA0",
        "Target − previous (MAD display)",
        "Following − target (MAD display)",
    ]
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.3), constrained_layout=True)
    for index, (axis, array, title) in enumerate(zip(axes, arrays, titles)):
        if index < 3:
            low, high = display_limits(array)
            axis.imshow(array, cmap="gray", origin="upper", vmin=low, vmax=high)
        else:
            axis.imshow(array, cmap="gray", origin="upper", vmin=0, vmax=1)
        axis.add_patch(
            Circle(
                (center_x, center_y), radius, fill=False, edgecolor="#0072B2",
                linewidth=1.5, linestyle="--",
            )
        )
        axis.set_title(title, fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle(f"Blind frame {row['blind_frame_id']} — assess only inside blue ROI")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130, format="jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


def render_candidate_case(row: dict[str, Any], output: Path, crop_size: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    previous = rotated_raw(row["previous_source_filename"])
    current = rotated_raw(row["current_source_filename"])
    backward = normalized_difference(
        row["current_source_filename"], row["previous_source_filename"]
    )
    following_path = row["following_source_filename"]
    if following_path:
        following = rotated_raw(following_path)
        forward = normalized_difference(following_path, row["current_source_filename"])
    else:
        following = current * float("nan")
        forward = backward * float("nan")
    x = float(row["centroid_x"])
    y = float(row["centroid_y"])
    local_arrays = [
        crop(previous, x, y, crop_size),
        crop(current, x, y, crop_size),
        crop(following, x, y, crop_size),
        crop(backward, x, y, crop_size),
        crop(forward, x, y, crop_size),
    ]
    full_low, full_high = display_limits(current)
    local_limits = [display_limits(array) for array in local_arrays[:3]]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.4), constrained_layout=True)
    axes[0, 0].imshow(current, cmap="gray", origin="upper", vmin=full_low, vmax=full_high)
    axes[0, 0].set_title("Whole target IMAGEDATA0 (context)")
    titles = [
        "Previous source crop", "Target source crop", "Following source crop",
        "Target − previous crop", "Following − target crop",
    ]
    positions = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    for index, (array, title, position) in enumerate(zip(local_arrays, titles, positions)):
        axis = axes[position]
        if index < 3:
            low, high = local_limits[index]
            axis.imshow(array, cmap="gray", origin="upper", vmin=low, vmax=high)
        else:
            axis.imshow(array, cmap="gray", origin="upper", vmin=0, vmax=1)
        axis.set_title(title)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle(
        f"Blind candidate {row['blind_candidate_id']} — candidate is centered in local crops"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130, format="jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


def reviewer_rows(
    rows: list[dict[str, Any]],
    *,
    reviewer_seed: int,
    id_field: str,
    image_prefix: str,
    form_fields: list[str],
) -> list[dict[str, Any]]:
    shuffled = list(rows)
    random.Random(reviewer_seed).shuffle(shuffled)
    output = []
    for order, row in enumerate(shuffled, 1):
        identifier = row[id_field]
        values = {
            "review_order": order,
            id_field: identifier,
            "image_file": f"{image_prefix}/{identifier}.jpg",
        }
        values.update({field: "" for field in form_fields})
        output.append(values)
    return output


def write_html_index(path: Path, title: str, rows: list[dict[str, Any]], id_field: str) -> None:
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title>",
        "<style>body{font-family:Arial,sans-serif;margin:2rem}.case{margin:0 0 2rem}"
        "img{max-width:100%;border:1px solid #777}code{font-size:1rem}</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
        "<p>Complete the accompanying CSV in this exact order. Do not access private keys.</p>",
    ]
    for row in rows:
        parts.append(
            f"<div class='case'><h2>{row['review_order']}. "
            f"<code>{html.escape(str(row[id_field]))}</code></h2>"
            f"<img loading='lazy' src='{html.escape(str(row['image_file']))}'></div>"
        )
    parts.append("</body></html>")
    path.write_text("\n".join(parts) + "\n")


def main() -> None:
    args = parse_args()
    if args.candidate_crop_size % 2 != 1:
        raise ValueError("candidate crop size must be odd")
    output = args.output.resolve()
    public = output / "public_review"
    private = output / "private_keys_DO_NOT_SHARE_WITH_REVIEWERS"
    frame_images = public / "frame_images"
    candidate_images = public / "candidate_images"
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)

    archive_rows = add_temporal_neighbors(parse_archive(args.archive_2005))
    frame_sample = select_frame_sample(
        archive_rows,
        seed=args.seed,
        per_season=args.frames_per_season,
        maximum_per_night=args.maximum_frames_per_night,
        minimum_separation_minutes=args.minimum_within_night_separation_minutes,
    )
    frame_key = []
    for row in frame_sample:
        blind_id = stable_blind_id("BF", args.seed, row["source_filename"])
        frame_key.append({**row, "blind_frame_id": blind_id})
    frame_key.sort(key=lambda row: row["blind_frame_id"])

    components = read_csv(args.component_outcomes)
    unmatched = [
        row for row in components if row["object_outcome"] == "unadjudicated_candidate"
    ]
    matched = [row for row in components if row["object_outcome"] == "matched"]
    matched_controls = list(matched)
    random.Random(args.seed + 101).shuffle(matched_controls)
    matched_controls = matched_controls[: args.matched_control_count]
    development_by_id, development_by_night = development_index(
        args.development_image_manifest
    )
    inference_rows = {
        row["frame_id"]: row for row in read_csv(args.inference_manifest)
    }
    candidate_key = []
    for source_status, rows in (
        ("unmatched_candidate", unmatched),
        ("matched_positive_control", matched_controls),
    ):
        for row in rows:
            context = candidate_context(
                row["frame_id"], development_by_id, development_by_night
            )
            blind_id = stable_blind_id(
                "BC", args.seed, row["frame_detection_id"]
            )
            candidate_key.append(
                {
                    "blind_candidate_id": blind_id,
                    "source_status": source_status,
                    "frame_detection_id": row["frame_detection_id"],
                    "frame_id": row["frame_id"],
                    "timestamp": row["timestamp"],
                    "observing_night": row["observing_night"],
                    "season": row["season"],
                    "centroid_x": row["centroid_x"],
                    "centroid_y": row["centroid_y"],
                    "area_pixels": row["area_pixels"],
                    "preclip_area_pixels": row["preclip_area_pixels"],
                    "eccentricity": row["eccentricity"],
                    "max_score": row["max_score"],
                    "mean_score": row["mean_score"],
                    "inference_score_cache_path": inference_rows[row["frame_id"]][
                        "score_cache_path"
                    ],
                    **context,
                }
            )
    candidate_key.sort(key=lambda row: row["blind_candidate_id"])

    frame_fields = [
        "frame_usability",
        "frame_label",
        "ripple_count_estimate",
        "confidence",
        "notes",
    ]
    candidate_fields = [
        "morphology_label",
        "confidence",
        "artifact_subtype",
        "temporal_coherence",
        "visible_in_source_image",
        "visible_in_difference",
        "notes",
    ]
    frame_a = reviewer_rows(
        frame_key, reviewer_seed=args.seed + 1, id_field="blind_frame_id",
        image_prefix="frame_images", form_fields=frame_fields,
    )
    frame_b = reviewer_rows(
        frame_key, reviewer_seed=args.seed + 2, id_field="blind_frame_id",
        image_prefix="frame_images", form_fields=frame_fields,
    )
    candidate_a = reviewer_rows(
        candidate_key, reviewer_seed=args.seed + 3, id_field="blind_candidate_id",
        image_prefix="candidate_images", form_fields=candidate_fields,
    )
    candidate_b = reviewer_rows(
        candidate_key, reviewer_seed=args.seed + 4, id_field="blind_candidate_id",
        image_prefix="candidate_images", form_fields=candidate_fields,
    )
    write_csv(public / "reviewer_A_frame_labels.csv", frame_a)
    write_csv(public / "reviewer_B_frame_labels.csv", frame_b)
    write_csv(public / "reviewer_A_candidate_morphology.csv", candidate_a)
    write_csv(public / "reviewer_B_candidate_morphology.csv", candidate_b)
    write_csv(private / "frame_randomization_key.csv", frame_key)
    write_csv(private / "candidate_randomization_key.csv", candidate_key)
    write_html_index(
        public / "reviewer_A_frame_index.html", "Reviewer A: blind frame audit",
        frame_a, "blind_frame_id",
    )
    write_html_index(
        public / "reviewer_B_frame_index.html", "Reviewer B: blind frame audit",
        frame_b, "blind_frame_id",
    )
    write_html_index(
        public / "reviewer_A_candidate_index.html",
        "Reviewer A: blind candidate morphology", candidate_a,
        "blind_candidate_id",
    )
    write_html_index(
        public / "reviewer_B_candidate_index.html",
        "Reviewer B: blind candidate morphology", candidate_b,
        "blind_candidate_id",
    )

    if not args.skip_images:
        for number, row in enumerate(frame_key, 1):
            render_frame_case(
                row, frame_images / f"{row['blind_frame_id']}.jpg",
                args.roi_center_x, args.roi_center_y, args.roi_radius,
            )
            if number % 25 == 0 or number == len(frame_key):
                print(f"rendered frame cases {number}/{len(frame_key)}", flush=True)
        for number, row in enumerate(candidate_key, 1):
            render_candidate_case(
                row, candidate_images / f"{row['blind_candidate_id']}.jpg",
                args.candidate_crop_size,
            )
            if number % 25 == 0 or number == len(candidate_key):
                print(
                    f"rendered candidate cases {number}/{len(candidate_key)}",
                    flush=True,
                )

    frame_counts = Counter(row["season"] for row in frame_key)
    candidate_counts = Counter(row["source_status"] for row in candidate_key)
    candidate_seasons = Counter(row["season"] for row in candidate_key)
    manifest = {
        "status": "COMPLETE_BLIND_REVIEW_PACKAGE" if not args.skip_images
        else "TABLES_ONLY_IMAGES_SKIPPED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "frame_review": {
            "source": "2005 archive outside current 2003-2004 radius-selection cohort",
            "checkpoint_independence_status": "unknown because historical checkpoint training lineage is unavailable",
            "sampling": {
                "frames_per_season": args.frames_per_season,
                "maximum_frames_per_night": args.maximum_frames_per_night,
                "minimum_within_night_separation_minutes":
                    args.minimum_within_night_separation_minutes,
                "requires_valid_previous_and_following_118.5_to_121.5_seconds": True,
            },
            "total_cases": len(frame_key),
            "season_counts": dict(frame_counts),
            "unique_nights": len({row["observing_night"] for row in frame_key}),
        },
        "candidate_review": {
            "unmatched_radius150_candidates": len(unmatched),
            "matched_positive_controls": len(matched_controls),
            "total_blinded_cases": len(candidate_key),
            "source_status_counts": dict(candidate_counts),
            "season_counts": dict(candidate_seasons),
            "candidate_crop_size": args.candidate_crop_size,
        },
        "blinding": {
            "reviewer_forms_contain_model_metadata": False,
            "reviewer_images_contain_model_contours_or_manual_marks": False,
            "reviewer_A_and_B_orders_are_independently_randomized": True,
            "private_keys_must_remain_hidden_until_both_reviews_are_locked": True,
        },
        "inputs": {
            "archive_2005": str(args.archive_2005.resolve()),
            "development_image_manifest": {
                "path": str(args.development_image_manifest.resolve()),
                "sha256": sha256(args.development_image_manifest),
            },
            "inference_manifest": {
                "path": str(args.inference_manifest.resolve()),
                "sha256": sha256(args.inference_manifest),
            },
            "component_outcomes": {
                "path": str(args.component_outcomes.resolve()),
                "sha256": sha256(args.component_outcomes),
            },
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    instructions = f"""# Blind review instructions

Do not open `private_keys_DO_NOT_SHARE_WITH_REVIEWERS` until both reviewers
have returned locked forms.

## Frame audit

Review the target frame only inside the blue radius-{args.roi_radius:g} ROI.
Use the source-IMAGEDATA0 temporal context and both signed-difference displays.

Allowed `frame_usability` values:

- `usable`
- `unusable`

Allowed `frame_label` values:

- `ripple_present`
- `no_ripple_present`
- `ambiguous`
- `insufficient_information`

Use `insufficient_information` for missing/corrupt/inadequate imagery and
`ambiguous` when imagery is usable but ripple morphology is uncertain.
Allowed confidence values are `high`, `medium`, and `low`.

## Candidate morphology

The candidate location is centered in every local crop. Judge morphology
without inferring meaning from the crop selection itself.

Allowed `morphology_label` values:

- `clear_ripple_like`
- `ambiguous`
- `non_ripple_or_artifact`
- `insufficient_information`

Allowed confidence values are `high`, `medium`, and `low`. Use
`yes`, `no`, or `uncertain` for temporal coherence and visibility fields.
Suggested artifact subtypes are `star_or_subtraction_residual`, `cloud`,
`large_scale_front`, `field_of_view_or_edge`, `instrumental`, `unstructured_noise`,
`other`, and `not_applicable`.

## Independence

Reviewers work independently and do not discuss cases before both initial
forms are locked. Scores, contours, manual marks, timestamps, seasons, and
matched/unmatched status are deliberately hidden. Bookkeeping review occurs
only after morphology review is complete.
"""
    (public / "REVIEWER_INSTRUCTIONS.md").write_text(instructions)
    (private / "PRIVATE_README.md").write_text(
        "# Private decoding keys\n\n"
        "Do not share this directory with either reviewer until both initial "
        "review forms are complete and write-protected. It contains timestamps, "
        "seasons, model scores, coordinates, and matched-control status.\n"
    )
    (output / "README.md").write_text(
        "# Radius-150 blind validation review package\n\n"
        f"- Frame audit: {len(frame_key)} blinded 2005 cases "
        f"({args.frames_per_season} per season).\n"
        f"- Candidate morphology audit: {len(unmatched)} unmatched radius-150 "
        f"components plus {len(matched_controls)} hidden matched controls.\n"
        "- Reviewers A and B have independently randomized form and HTML orders.\n"
        "- Share only the appropriate files under `public_review/` with each reviewer.\n"
        "- Do not share `private_keys_DO_NOT_SHARE_WITH_REVIEWERS/` until both "
        "initial reviews are complete and locked.\n\n"
        "Begin by reading `public_review/REVIEWER_INSTRUCTIONS.md`. The frame "
        "forms establish blinded human frame labels; model inference on these "
        "2005 cases is a separate locked evaluation step. The candidate forms "
        "are morphology-only; bookkeeping review occurs after morphology labels "
        "are locked.\n"
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
