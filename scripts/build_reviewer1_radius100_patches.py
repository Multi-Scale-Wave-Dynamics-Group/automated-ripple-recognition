#!/usr/bin/env python3
"""Export strict zero-overlap 41x41 disagreement patches for a radial ROI.

The comparison is patch/object level and is limited to the manually positive
frame cohort for which locked-model score caches exist.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, rotate
from skimage.measure import label, regionprops

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ripple_rebuttal.manual_validation import smooth_hamming
from scripts.infer_timediff_contours import valid_model_support


PATCH_SIZE = 41
HALF = PATCH_SIZE // 2
STRIDE = 5
THRESHOLD = 0.99
ROI_CENTER = (212.5, 203.5)
ROI_RADIUS = 100.0
MINIMUM_AREA = 100
MAXIMUM_ECCENTRICITY = 0.95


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
    return prefix + hashlib.sha256(value.encode()).hexdigest()[:12].upper()


def roi_detection_id(
    frame_id: str, mask: np.ndarray, radius: float = ROI_RADIUS
) -> str:
    """Return a stable identifier for a retained, ROI-clipped component."""
    digest = hashlib.sha256()
    digest.update(f"{frame_id}|8|{radius:g}|".encode())
    digest.update(mask.tobytes())
    return f"r{radius:g}_detection_" + digest.hexdigest()[:16]


@lru_cache(maxsize=16)
def load_source(path_string: str) -> np.ndarray:
    import xarray as xr

    with xr.open_dataset(path_string, engine="netcdf4") as dataset:
        return np.squeeze(dataset["IMAGEDATA0"].values).astype(float)


@lru_cache(maxsize=16)
def canonical_uint8(current_path: str, previous_path: str) -> np.ndarray:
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
        raise ValueError(f"crop at ({x}, {y}) exceeds {width}x{height}")
    return x0, y0, x1, y1


def save_patch(array: np.ndarray, bounds: tuple[int, int, int, int], path: Path) -> str:
    from PIL import Image

    x0, y0, x1, y1 = bounds
    patch = array[y0:y1, x0:x1]
    if patch.shape != (PATCH_SIZE, PATCH_SIZE):
        raise ValueError(f"unexpected crop shape {patch.shape} for {path}")
    Image.fromarray(patch).save(path)
    return sha256(path)


def manual_support(mark: dict[str, str], shape: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    bounds = crop_bounds(float(mark["centroid_x"]), float(mark["centroid_y"]), shape)
    x0, y0, x1, y1 = bounds
    support = np.zeros(shape, dtype=bool)
    support[y0:y1, x0:x1] = True
    return support, bounds


def component_patch_center(
    score_grid: np.ndarray, mask: np.ndarray
) -> tuple[float, float, float, str]:
    grid_y, grid_x = np.indices(score_grid.shape)
    center_x = grid_x * STRIDE + HALF
    center_y = grid_y * STRIDE + HALF
    inside = mask[center_y, center_x]
    eligible = inside & (score_grid > THRESHOLD)
    rule = "highest_raw_score_gt_0.99_center_inside_component"
    if not np.any(eligible):
        rows, columns = np.nonzero(mask)
        x0, x1 = int(columns.min()), int(columns.max()) + 1
        y0, y1 = int(rows.min()), int(rows.max()) + 1
        eligible = (
            (center_x + HALF >= x0)
            & (center_x - HALF < x1)
            & (center_y + HALF >= y0)
            & (center_y - HALF < y1)
            & (score_grid > THRESHOLD)
        )
        rule = "highest_raw_score_gt_0.99_window_intersects_component"
    if not np.any(eligible):
        raise ValueError("retained component has no associated raw window > 0.99")
    values = np.where(eligible, score_grid, -np.inf)
    row, column = np.unravel_index(int(np.argmax(values)), values.shape)
    return (
        float(center_x[row, column]),
        float(center_y[row, column]),
        float(score_grid[row, column]),
        rule,
    )


def retained_components(
    score_grid: np.ndarray,
    shape: tuple[int, int],
    roi: np.ndarray,
) -> list[dict[str, Any]]:
    height, width = shape
    full_score = smooth_hamming(score_grid, height, width, PATCH_SIZE, STRIDE)
    valid_support, _, _ = valid_model_support(shape, shape)
    support_edge = valid_support & binary_dilation(
        ~valid_support, structure=np.ones((3, 3), dtype=bool)
    )
    labels = label(full_score > THRESHOLD, connectivity=2)
    result: list[dict[str, Any]] = []
    for region in regionprops(labels, intensity_image=full_score):
        preclip_mask = labels == region.label
        if np.any(preclip_mask & ~valid_support) or np.any(preclip_mask & support_edge):
            continue
        if region.area < MINIMUM_AREA or region.eccentricity > MAXIMUM_ECCENTRICITY:
            continue
        mask = preclip_mask & roi
        if not np.any(mask):
            continue
        rows, columns = np.nonzero(mask)
        values = full_score[mask]
        result.append(
            {
                "mask": mask,
                "area_pixels": int(mask.sum()),
                "preclip_area_pixels": int(region.area),
                "eccentricity": float(region.eccentricity),
                "max_score": float(values.max()),
                "bbox_xmin": int(columns.min()),
                "bbox_ymin": int(rows.min()),
                "bbox_xmax": int(columns.max()) + 1,
                "bbox_ymax": int(rows.max()) + 1,
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("reviewer1_response"))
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

    patch_root = output / "patch-level"
    manual_only_dir = patch_root / "manual_ripple_model_missed"
    model_only_dir = patch_root / "model_only_manual_unmarked"
    manual_only_dir.mkdir(parents=True)
    model_only_dir.mkdir()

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
    for mark in manuals:
        support, bounds = manual_support(mark, shape)
        if bool((support & ~roi).any()):
            continue
        if mark["frame_id"] not in inference:
            raise ValueError(f"manual frame missing inference row: {mark['frame_id']}")
        manual_by_frame[mark["frame_id"]].append(
            {"row": mark, "support": support, "bounds": bounds}
        )

    eligible_manuals = sum(len(rows) for rows in manual_by_frame.values())
    available_manuals = 0
    retained_count = 0
    strict_manuals: list[dict[str, Any]] = []
    strict_models: list[dict[str, Any]] = []

    for frame_id in sorted(manual_by_frame):
        frame = inference[frame_id]
        if not frame["inference_status"].startswith("created"):
            continue
        marks = manual_by_frame[frame_id]
        available_manuals += len(marks)
        with np.load(frame["score_cache_path"]) as stored:
            score_grid = stored["score_grid"]
        components = retained_components(score_grid, shape, roi)
        retained_count += len(components)

        for manual_index, mark in enumerate(marks, 1):
            overlaps = [
                int((mark["support"] & component["mask"]).sum())
                for component in components
            ]
            if not any(overlaps):
                strict_manuals.append(
                    {
                        **mark,
                        "frame": frame,
                        "score_grid": score_grid.copy(),
                        "frame_review_label": f"M{manual_index}",
                    }
                )

        for index, component in enumerate(components, 1):
            component["frame_detection_id"] = roi_detection_id(
                frame_id, component["mask"], radius
            )
            overlaps = [
                int((component["mask"] & mark["support"]).sum()) for mark in marks
            ]
            if not any(overlaps):
                strict_models.append(
                    {
                        "component": component,
                        "frame_review_label": f"C{index}",
                        "frame": frame,
                        "frame_id": frame_id,
                        "score_grid": score_grid.copy(),
                    }
                )

    manifest: list[dict[str, Any]] = []
    for item in strict_manuals:
        mark = item["row"]
        frame = item["frame"]
        previous = images[frame["previous_frame_id"]]["source_filename"]
        current = mark["source_filename"]
        array = canonical_uint8(current, previous)
        patch_id = mark["manual_annotation_id"]
        frame_review_label = item["frame_review_label"]
        patch_title = f"{frame_review_label} | {patch_id} | {mark['frame_id']}"
        path = manual_only_dir / (
            f"{frame_review_label}_{patch_id}_{mark['frame_id']}.png"
        )
        patch_hash = save_patch(array, item["bounds"], path)
        x0, y0, x1, y1 = item["bounds"]
        manifest.append(
            {
                "patch_id": patch_id,
                "patch_title": patch_title,
                "frame_review_label": frame_review_label,
                "folder": manual_only_dir.name,
                "comparison_class": "manual_ripple_zero_model_component_overlap",
                "label_status": "MANUAL_CATALOG_RIPPLE",
                "source_object_id": mark["manual_annotation_id"],
                "frame_id": mark["frame_id"],
                "timestamp": mark["timestamp"],
                "observing_night": mark["observing_night"],
                "source_file": current,
                "previous_source_file": previous,
                "center_x": mark["centroid_x"],
                "center_y": mark["centroid_y"],
                "crop_xmin": x0,
                "crop_ymin": y0,
                "crop_xmax_exclusive": x1,
                "crop_ymax_exclusive": y1,
                "center_selection_rule": "exact_manual_41x41_support",
                "raw_window_ripple_score": "",
                "operational_component_max_score": "",
                "overlap_pixels_with_any_opposite_object": 0,
                "patch_path": str(path.relative_to(output)),
                "patch_sha256": patch_hash,
            }
        )

    for item in strict_models:
        frame = item["frame"]
        frame_id = item["frame_id"]
        component = item["component"]
        previous = images[frame["previous_frame_id"]]["source_filename"]
        current = images[frame_id]["source_filename"]
        array = canonical_uint8(current, previous)
        x, y, raw_score, rule = component_patch_center(
            item["score_grid"], component["mask"]
        )
        bounds = crop_bounds(x, y, shape)
        object_key = component["frame_detection_id"]
        patch_id = stable_id(f"R{radius_label}_099_", object_key)
        frame_review_label = item["frame_review_label"]
        patch_title = f"{frame_review_label} | {patch_id} | {frame_id}"
        path = model_only_dir / f"{frame_review_label}_{patch_id}_{frame_id}.png"
        patch_hash = save_patch(array, bounds, path)
        x0, y0, x1, y1 = bounds
        manifest.append(
            {
                "patch_id": patch_id,
                "patch_title": patch_title,
                "frame_review_label": frame_review_label,
                "folder": model_only_dir.name,
                "comparison_class": "threshold099_model_component_zero_manual_support_overlap",
                "label_status": "UNADJUDICATED_MANUAL_CATALOG_UNMARKED",
                "source_object_id": object_key,
                "frame_id": frame_id,
                "timestamp": frame["timestamp"],
                "observing_night": frame["observing_night"],
                "source_file": current,
                "previous_source_file": previous,
                "center_x": x,
                "center_y": y,
                "crop_xmin": x0,
                "crop_ymin": y0,
                "crop_xmax_exclusive": x1,
                "crop_ymax_exclusive": y1,
                "center_selection_rule": rule,
                "raw_window_ripple_score": raw_score,
                "operational_component_max_score": component["max_score"],
                "overlap_pixels_with_any_opposite_object": 0,
                "patch_path": str(path.relative_to(output)),
                "patch_sha256": patch_hash,
            }
        )

    fields = list(manifest[0])
    with (output / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)

    summary = {
        "selection": "strict_zero_pixel_overlap",
        "scope": (
            f"all evaluable frames in the radius-{radius_label} manually positive validation cohort"
        ),
        "score_rule": "interpolated_Hamming_smoothed_score > 0.99",
        "patch_size": [PATCH_SIZE, PATCH_SIZE],
        "roi": {
            "center_xy": list(ROI_CENTER),
            "radius_pixels": radius,
            "handling": "clip_after_preclip_morphology_filters",
        },
        "component_filters": {
            "minimum_preclip_area_pixels": MINIMUM_AREA,
            "maximum_preclip_eccentricity": MAXIMUM_ECCENTRICITY,
            "connectivity": 8,
        },
        "eligible_manual_objects": eligible_manuals,
        "evaluable_manual_objects": available_manuals,
        "retained_threshold099_model_components": retained_count,
        "manual_ripple_model_missed_patches": len(strict_manuals),
        "model_only_manual_unmarked_patches": len(strict_models),
        "label_warning": (
            "The manual catalog contains positive locations, not explicit negative "
            "labels. Therefore model-only/manual-unmarked patches are unadjudicated "
            "and cannot be called confirmed non-ripples without independent review."
        ),
        "source_hashes": {
            "manual_annotations": {"path": str(manual_path), "sha256": sha256(manual_path)},
            "inference_manifest": {"path": str(inference_path), "sha256": sha256(inference_path)},
            "image_manifest": {"path": str(image_path), "sha256": sha256(image_path)},
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "README.md").write_text(
        f"# Reviewer 1 radius-{radius_label} strict disagreement patches\n\n"
        f"- `patch-level/manual_ripple_model_missed/`: {len(strict_manuals)} manual 41x41 "
        "ripple supports with zero pixels overlapping every retained >0.99 "
        "model component in that frame.\n"
        f"- `patch-level/model_only_manual_unmarked/`: {len(strict_models)} retained >0.99 "
        "model components with zero pixels overlapping every manual 41x41 "
        "support in that frame.\n\n"
        f"The radius-{radius_label} ROI is centered at (212.5, 203.5). Model components "
        "are filtered before clipping to the ROI, matching the repository's "
        "clip-after-filter ROI handling. The comparison uses filled "
        "component pixels, not only a plotted contour outline.\n\n"
        "Every patch title and filename begins with its frame-review label: "
        "`M#` identifies the numbered manual support and `C#` identifies the "
        "numbered retained model-component contour in that frame. These labels "
        "use the exact ordering shown in `frame_review/`.\n\n"
        "**Scientific-label warning:** the manual catalog supplies positive "
        "ripple locations but no explicit negative labels. Consequently, "
        "`patch-level/model_only_manual_unmarked/` is an unadjudicated model-only set, "
        "not a confirmed non-ripple set. Human review is required before "
        "using these patches as negative examples.\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
