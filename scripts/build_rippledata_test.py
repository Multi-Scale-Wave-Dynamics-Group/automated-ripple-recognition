#!/usr/bin/env python3
"""Build strict zero-overlap disagreement patches at score threshold 0.99.

``ripple/`` contains eligible manual 41x41 supports sharing zero pixels with
every eligible threshold-0.99 model component in the same frame.
``none/`` contains eligible threshold-0.99 model components sharing zero
pixels with every eligible manual support in the same frame.  Model-only
patches remain unadjudicated and are not confirmed non-ripples.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any


PATCH_SIZE = 41
HALF = PATCH_SIZE // 2
THRESHOLD = 0.99
ROI_CENTER = (212.5, 203.5)
ROI_RADIUS = 100.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_id(prefix: str, value: str) -> str:
    return prefix + hashlib.sha256(value.encode()).hexdigest()[:10].upper()


def decode_mask(value: str):
    import numpy as np

    encoded = json.loads(value)
    shape = tuple(int(item) for item in encoded["shape"])
    mask = np.zeros(shape[0] * shape[1], dtype=bool)
    for start, length in encoded["runs"]:
        mask[int(start) : int(start) + int(length)] = True
    return mask.reshape(shape)


def roi_mask(shape: tuple[int, int]):
    import numpy as np

    yy, xx = np.indices(shape)
    return (
        (xx - ROI_CENTER[0]) ** 2 + (yy - ROI_CENTER[1]) ** 2
        <= ROI_RADIUS**2
    )


def manual_support(row: dict[str, str], shape: tuple[int, int]):
    import numpy as np

    x0, y0, x1, y1 = (
        int(row["support_xmin"]),
        int(row["support_ymin"]),
        int(row["support_xmax"]),
        int(row["support_ymax"]),
    )
    if x1 - x0 != PATCH_SIZE or y1 - y0 != PATCH_SIZE:
        raise ValueError(
            f"manual support {row['manual_annotation_id']} is not 41x41"
        )
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


@lru_cache(maxsize=16)
def load_source(path_string: str):
    import numpy as np
    import xarray as xr

    with xr.open_dataset(path_string, engine="netcdf4") as dataset:
        return np.squeeze(dataset["IMAGEDATA0"].values).astype(float)


@lru_cache(maxsize=16)
def canonical_uint8(current_path: str, previous_path: str):
    """Reproduce the signed-difference/MAD/legacy-uint8 model input."""
    import numpy as np
    from scipy.ndimage import rotate

    current = load_source(current_path)
    previous = load_source(previous_path)
    if current.shape != previous.shape:
        raise ValueError(
            f"source shape mismatch: {current_path} {current.shape} versus "
            f"{previous_path} {previous.shape}"
        )
    difference = rotate(current - previous, 90, reshape=False)
    center = np.median(difference)
    spread = np.median(np.abs(difference - center))
    if not np.isfinite(spread) or spread <= 0:
        raise ValueError(f"invalid full-frame MAD for {current_path}")
    normalized = np.clip(0.5 * (difference - center) / (4 * spread) + 0.5, 0, 1)
    return (normalized * 255).astype(np.uint8)


def crop_bounds(x: float, y: float, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    cx, cy = int(round(x)), int(round(y))
    x0, y0 = cx - HALF, cy - HALF
    x1, y1 = x0 + PATCH_SIZE, y0 + PATCH_SIZE
    height, width = shape
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        raise ValueError(
            f"crop centered at ({x}, {y}) exceeds {width}x{height} image"
        )
    return x0, y0, x1, y1


def model_patch_center(
    detection: dict[str, str], component_mask, threshold: float
) -> tuple[float, float, float, str]:
    """Select an actual 41x41 CNN window scored above the locked threshold."""
    import numpy as np

    with np.load(detection["score_cache_path"]) as stored:
        score_grid = stored["score_grid"]
    grid_y, grid_x = np.indices(score_grid.shape)
    center_x = grid_x * 5 + HALF
    center_y = grid_y * 5 + HALF

    inside = component_mask[center_y, center_x]
    eligible = inside & (score_grid > threshold)
    rule = "highest_raw_score_gt_0.99_center_inside_component"
    if not np.any(eligible):
        x0, y0, x1, y1 = (
            int(detection["bbox_xmin"]),
            int(detection["bbox_ymin"]),
            int(detection["bbox_xmax"]),
            int(detection["bbox_ymax"]),
        )
        intersects = (
            (center_x + HALF >= x0)
            & (center_x - HALF < x1)
            & (center_y + HALF >= y0)
            & (center_y - HALF < y1)
        )
        eligible = intersects & (score_grid > threshold)
        rule = "highest_raw_score_gt_0.99_window_intersects_component"
    if not np.any(eligible):
        raise ValueError(
            f"{detection['frame_detection_id']} has no raw CNN window above "
            f"{threshold} associated with its retained component"
        )
    values = np.where(eligible, score_grid, -np.inf)
    row, column = np.unravel_index(int(np.argmax(values)), values.shape)
    return (
        float(center_x[row, column]),
        float(center_y[row, column]),
        float(score_grid[row, column]),
        rule,
    )


def save_patch(array, bounds: tuple[int, int, int, int], output: Path) -> str:
    from PIL import Image

    x0, y0, x1, y1 = bounds
    patch = array[y0:y1, x0:x1]
    if patch.shape != (PATCH_SIZE, PATCH_SIZE):
        raise ValueError(f"unexpected crop shape {patch.shape} for {output}")
    Image.fromarray(patch).save(output)
    return sha256(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("rippleData_test"))
    args = parser.parse_args()

    repo = args.repo.resolve()
    output = args.output if args.output.is_absolute() else repo / args.output
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} exists and is non-empty")
    none_dir, ripple_dir = output / "none", output / "ripple"
    none_dir.mkdir(parents=True, exist_ok=True)
    ripple_dir.mkdir(parents=True, exist_ok=True)

    audit_root = repo / "outputs/reviewer1_unmatched_component_audit_20260729_v1"
    manual_path = audit_root / "catalogs/manual_objects.csv"
    detections_path = (
        repo
        / "outputs/manual_location_validation_20260722/"
        "model_099_timediff_detections.csv"
    )
    frames_path = (
        repo
        / "outputs/manual_location_validation_20260722/"
        "model_099_timediff_overlay_manifest.csv"
    )
    images_path = (
        repo
        / "outputs/reconstructed_ablation_corrected/prepared/image_manifest.csv"
    )
    run_manifest_path = (
        repo
        / "outputs/manual_location_validation_20260722/"
        "model_099_timediff_run_manifest.json"
    )

    manuals = read_csv(manual_path)
    detections = read_csv(detections_path)
    frames = {row["frame_id"]: row for row in read_csv(frames_path)}
    images = {row["image_id"]: row for row in read_csv(images_path)}
    shape = (int(detections[0]["image_height"]), int(detections[0]["image_width"]))
    roi = roi_mask(shape)

    manual_by_frame: dict[str, list[tuple[dict[str, str], Any]]] = defaultdict(list)
    for row in manuals:
        support = manual_support(row, shape)
        if support.sum() != PATCH_SIZE**2 or bool((support & ~roi).any()):
            raise ValueError(
                f"manual catalog contains non-eligible support "
                f"{row['manual_annotation_id']}"
            )
        if not frames[row["frame_id"]]["inference_status"].startswith("created"):
            raise ValueError(
                f"manual object {row['manual_annotation_id']} lacks valid "
                "threshold-0.99 inference"
            )
        manual_by_frame[row["frame_id"]].append((row, support))

    model_by_frame: dict[str, list[tuple[dict[str, str], Any]]] = defaultdict(list)
    for row in detections:
        # Reproduce the repository's primary radius-100 validation cohort:
        # only frames containing at least one eligible manual support enter
        # the object comparison.
        if row["frame_id"] not in manual_by_frame:
            continue
        if not frames[row["frame_id"]]["inference_status"].startswith("created"):
            continue
        mask = decode_mask(row["mask_rle"])
        # Match the existing radius-100 primary validation: retain a component
        # only when its complete mask lies inside the radius-100 ROI.
        if mask.shape == shape and bool(mask.any()) and not bool((mask & ~roi).any()):
            model_by_frame[row["frame_id"]].append((row, mask))

    strict_models: list[tuple[dict[str, str], Any]] = []
    for frame_id, models in model_by_frame.items():
        supports = [support for _, support in manual_by_frame.get(frame_id, [])]
        for detection, mask in models:
            if not any(bool((mask & support).any()) for support in supports):
                strict_models.append((detection, mask))

    strict_manuals: list[tuple[dict[str, str], Any]] = []
    for frame_id, marks in manual_by_frame.items():
        masks = [mask for _, mask in model_by_frame.get(frame_id, [])]
        for manual, support in marks:
            if not any(bool((support & mask).any()) for mask in masks):
                strict_manuals.append((manual, support))

    manifest: list[dict[str, Any]] = []
    for detection, mask in strict_models:
        patch_id = stable_id("R099_", detection["frame_detection_id"])
        current = detection["source_filename"]
        previous = detection["previous_source_filename"]
        array = canonical_uint8(current, previous)
        x, y, score, center_rule = model_patch_center(detection, mask, THRESHOLD)
        bounds = crop_bounds(x, y, array.shape)
        patch_path = none_dir / f"{patch_id}_{detection['frame_id']}.png"
        patch_hash = save_patch(array, bounds, patch_path)
        x0, y0, x1, y1 = bounds
        manifest.append(
            {
                "patch_id": patch_id,
                "folder": "none",
                "requested_category": "threshold099_model_component_zero_manual_support_overlap",
                "scientific_label_status": "UNADJUDICATED_NOT_CONFIRMED_NON_RIPPLE",
                "source_object_id": detection["frame_detection_id"],
                "frame_id": detection["frame_id"],
                "timestamp": detection["timestamp"],
                "observing_night": detection["observing_night"],
                "source_file": current,
                "previous_source_file": previous,
                "center_x": x,
                "center_y": y,
                "crop_xmin": x0,
                "crop_ymin": y0,
                "crop_xmax_exclusive": x1,
                "crop_ymax_exclusive": y1,
                "center_selection_rule": center_rule,
                "raw_window_ripple_score": score,
                "operational_component_max_score": detection["max_score"],
                "overlap_pixels_with_any_opposite_object": 0,
                "patch_path": str(patch_path),
                "patch_sha256": patch_hash,
            }
        )

    for manual, support in strict_manuals:
        frame = frames[manual["frame_id"]]
        previous_id = frame["previous_frame_id"]
        current = manual["source_file"]
        previous = images[previous_id]["source_filename"]
        array = canonical_uint8(current, previous)
        bounds = (
            int(manual["support_xmin"]),
            int(manual["support_ymin"]),
            int(manual["support_xmax"]),
            int(manual["support_ymax"]),
        )
        patch_path = (
            ripple_dir
            / f"{manual['manual_annotation_id']}_{manual['frame_id']}.png"
        )
        patch_hash = save_patch(array, bounds, patch_path)
        x0, y0, x1, y1 = bounds
        manifest.append(
            {
                "patch_id": manual["manual_annotation_id"],
                "folder": "ripple",
                "requested_category": "manual_ripple_zero_threshold099_component_overlap",
                "scientific_label_status": "MANUAL_CATALOG_RIPPLE",
                "source_object_id": manual["manual_annotation_id"],
                "frame_id": manual["frame_id"],
                "timestamp": manual["timestamp"],
                "observing_night": manual["observing_night"],
                "source_file": current,
                "previous_source_file": previous,
                "center_x": manual["centroid_x"],
                "center_y": manual["centroid_y"],
                "crop_xmin": x0,
                "crop_ymin": y0,
                "crop_xmax_exclusive": x1,
                "crop_ymax_exclusive": y1,
                "center_selection_rule": "exact_manual_41x41_support",
                "raw_window_ripple_score": "",
                "operational_component_max_score": "",
                "overlap_pixels_with_any_opposite_object": 0,
                "patch_path": str(patch_path),
                "patch_sha256": patch_hash,
            }
        )

    fields = list(manifest[0])
    with (output / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)

    sources = {
        "manual_objects": manual_path,
        "threshold099_detections": detections_path,
        "threshold099_frame_manifest": frames_path,
        "image_manifest": images_path,
        "threshold099_run_manifest": run_manifest_path,
    }
    summary = {
        "selection": "strict_zero_pixel_overlap",
        "score_rule": "interpolated_smoothed_score > 0.99",
        "component_filters": {
            "minimum_area_pixels": 100,
            "maximum_eccentricity": 0.95,
            "roi": "complete component inside radius 100 centered at (212.5,203.5)",
        },
        "patch_size": [PATCH_SIZE, PATCH_SIZE],
        "eligible_manual_objects": len(manuals),
        "eligible_threshold099_model_components": sum(
            len(rows) for rows in model_by_frame.values()
        ),
        "none_patches": len(strict_models),
        "ripple_patches": len(strict_manuals),
        "none_label_warning": (
            "Zero manual overlap does not prove non-ripple. Model-only patches "
            "must be independently adjudicated before class-0 use."
        ),
        "source_hashes": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in sources.items()
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "README.md").write_text(
        "# Threshold-0.99 strict disagreement patches\n\n"
        f"- `ripple/`: {len(strict_manuals)} manual ripple supports sharing "
        "zero pixels with every eligible threshold-0.99 model contour.\n"
        f"- `none/`: {len(strict_models)} eligible threshold-0.99 model "
        "components sharing zero pixels with every manual 41x41 support.\n\n"
        "Here, zero overlap means that no pixel inside a retained model "
        "component/contour falls within the 41x41 square centered on the "
        "manual annotation. It is not a centroid-distance rule.\n\n"
        "**Label warning:** `none/` contains unadjudicated model-only "
        "candidates. Zero overlap with the manual catalog does not prove that "
        "they are non-ripples. Independent human confirmation is required "
        "before using them as negative training or test data.\n\n"
        "The 0.99 inference uses signed adjacent-frame differences, full-frame "
        "MAD normalization, strict interpolated-smoothed score >0.99, minimum "
        "component area 100, maximum eccentricity 0.95, and complete-component "
        "inclusion inside the radius-100 ROI. Every exported `none` patch is "
        "an actual raw 41x41 CNN window with ripple score >0.99 associated "
        "with its retained component.\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
