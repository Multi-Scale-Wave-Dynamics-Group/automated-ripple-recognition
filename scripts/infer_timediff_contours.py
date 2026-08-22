#!/usr/bin/env python3
"""Infer and plot thresholded regions from explicit adjacent-frame differences."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.mark_manual_locations import add_marks, display_limits, mad_display
from ripple_rebuttal.manual_validation import _load_model, infer_score_grid, smooth_hamming


MODEL_COLOR = "#FF4FD8"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    fields = fields or (list(rows[0]) if rows else [])
    path.parent.mkdir(parents=True, exist_ok=True)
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


def rle(mask) -> list[list[int]]:
    import numpy as np

    indices = np.flatnonzero(mask.ravel())
    if not indices.size:
        return []
    starts = [int(indices[0])]
    lengths: list[int] = []
    length = 1
    for previous, current in zip(indices[:-1], indices[1:]):
        if int(current) == int(previous) + 1:
            length += 1
        else:
            lengths.append(length)
            starts.append(int(current))
            length = 1
    lengths.append(length)
    return [[start, run_length] for start, run_length in zip(starts, lengths)]


def legacy_inspection_bounds(shape: tuple[int, int], patch_size: int = 41, stride: int = 5):
    """Return the zero-based crop corresponding to the legacy yellow coverage frame."""
    height, width = shape
    nx = (width - patch_size) // stride + 1
    ny = (height - patch_size) // stride + 1
    x_min = int(1 + (patch_size - 1) / 2 + 5)
    x_max = int((nx - 1) * stride + 1 + (patch_size - 1) / 2 - 5)
    source_y_min = int(1 + (patch_size - 1) / 2 + 7)
    source_y_max = int((ny - 1) * stride + 1 + (patch_size - 1) / 2 - 3)
    y_min = height - source_y_max
    y_max = height - source_y_min
    return x_min, x_max, y_min, y_max


def valid_model_support(unrotated_shape: tuple[int, int], display_shape: tuple[int, int]):
    """Require every pixel in a 41x41 model window to come from the source array."""
    import numpy as np
    from scipy.ndimage import binary_erosion, rotate

    footprint = rotate(
        np.ones(unrotated_shape, dtype=np.uint8), 90, reshape=False,
        order=0, mode="constant", cval=0, prefilter=False,
    ).astype(bool)
    support = binary_erosion(footprint, structure=np.ones((41, 41), dtype=bool), border_value=0)
    x_min, x_max, y_min, y_max = legacy_inspection_bounds(display_shape)
    inspection_crop = np.zeros(display_shape, dtype=bool)
    inspection_crop[y_min : y_max + 1, x_min : x_max + 1] = True
    return support & inspection_crop, footprint, (x_min, x_max, y_min, y_max)


def extract_regions(
    full_score, valid_support, threshold: float, minimum_area: int,
    maximum_eccentricity: float, roi=None, roi_handling: str = "none",
):
    import numpy as np
    from scipy.ndimage import binary_dilation
    from skimage.measure import label, regionprops

    labels = label(full_score > threshold, connectivity=2)
    support_edge = valid_support & binary_dilation(~valid_support, structure=np.ones((3, 3), dtype=bool))
    positive_windows = None
    regions = []
    for region in regionprops(labels, intensity_image=full_score):
        mask = labels == region.label
        # Never clip a component at the admissible boundary: reject the whole
        # component if it extends outside or even touches that boundary.
        if np.any(mask & ~valid_support) or np.any(mask & support_edge):
            continue
        if region.area < minimum_area or region.eccentricity > maximum_eccentricity:
            continue
        original_area = int(region.area)
        original_eccentricity = float(region.eccentricity)
        if roi is not None:
            if roi_handling == "reject" and np.any(mask & ~roi):
                continue
            if roi_handling == "clip":
                mask = mask & roi
                if not np.any(mask):
                    continue
        weighted = full_score * mask
        total = float(weighted.sum())
        yy, xx = np.indices(mask.shape)
        mask_y, mask_x = np.nonzero(mask)
        minr, minc = int(mask_y.min()), int(mask_x.min())
        maxr, maxc = int(mask_y.max()) + 1, int(mask_x.max()) + 1
        regions.append(
            {
                "mask": mask,
                "area_pixels": int(mask.sum()),
                "eccentricity": original_eccentricity,
                "preclip_area_pixels": original_area,
                "preclip_eccentricity": original_eccentricity,
                "max_score": float(full_score[mask].max()),
                "mean_score": float(full_score[mask].mean()),
                "centroid_x": float((xx * weighted).sum() / total),
                "centroid_y": float((yy * weighted).sum() / total),
                "bbox_xmin": int(minc),
                "bbox_ymin": int(minr),
                "bbox_xmax": int(maxc),
                "bbox_ymax": int(maxr),
                "number_positive_windows": positive_windows,
            }
        )
    return regions


def add_regions(axis, regions: list[dict[str, Any]]) -> None:
    for region in regions:
        axis.contour(
            region["mask"].astype(float), levels=[0.5], colors=[MODEL_COLOR], linewidths=1.6
        )
        axis.scatter(
            [region["centroid_x"]], [region["centroid_y"]], marker="D",
            facecolors="none", edgecolors=MODEL_COLOR, s=38, linewidths=1.4,
        )


def apply_crop(axis, bounds) -> None:
    x_min, x_max, y_min, y_max = bounds
    axis.set_xlim(x_min - 0.5, x_max + 0.5)
    axis.set_ylim(y_max + 0.5, y_min - 0.5)


def render_valid(current, difference, annotations, regions, frame, previous, cadence_seconds,
                 display_footprint, bounds, output, threshold, roi_spec=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch

    normalized_difference = mad_display(difference)
    low, high = display_limits(current)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8), constrained_layout=True)
    current_display = current.copy()
    difference_display = normalized_difference.copy()
    current_display[~display_footprint] = float("nan")
    difference_display[~display_footprint] = float("nan")
    axes[0].imshow(current_display, cmap="gray", origin="upper", vmin=low, vmax=high)
    axes[0].set_title("Current archive frame (context)")
    axes[1].imshow(difference_display, cmap="gray", origin="upper", vmin=0, vmax=1)
    axes[1].set_title("MAD-normalized signed time difference")
    for axis in axes:
        add_regions(axis, regions)
        add_marks(axis, annotations)
        if roi_spec is not None:
            axis.add_patch(Circle(
                (roi_spec["center_x"], roi_spec["center_y"]), roi_spec["radius"],
                fill=False, edgecolor="#7CFC00", linewidth=1.2, linestyle="--",
            ))
        apply_crop(axis, bounds)
        axis.set_xlabel("x (column)")
        axis.set_ylabel("y (row)")
    handles = [
        Line2D([], [], color="#FFCC00", marker="+", linestyle="None", markersize=9,
               markeredgewidth=1.8, label="manual center"),
        Patch(facecolor="none", edgecolor="#00FFFF", linewidth=1.5,
              label="manual 41x41 support"),
        Line2D([], [], color=MODEL_COLOR, linewidth=1.6, marker="D", markerfacecolor="none",
               markersize=5, label=f"time-difference model region (threshold {threshold:g})"),
    ]
    if roi_spec is not None:
        handles.append(Line2D([], [], color="#7CFC00", linestyle="--", linewidth=1.2,
                              label=f"radius-{roi_spec['radius']:g} clipping boundary"))
    fig.legend(handles=handles, loc="lower center", ncol=3, framealpha=0.9)
    fig.suptitle(
        f"{frame['frame_id']} | {frame['timestamp']} | {len(regions)} model region(s)\n"
        f"signed difference = current - previous ({previous['timestamp']}; dt={cadence_seconds:.0f} s); "
        "legacy interior crop"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def render_unavailable(current, annotations, frame, reason, display_footprint, bounds, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    low, high = display_limits(current)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8), constrained_layout=True)
    current_display = current.copy()
    current_display[~display_footprint] = float("nan")
    axes[0].imshow(current_display, cmap="gray", origin="upper", vmin=low, vmax=high)
    axes[0].set_title("Current archive frame (context)")
    add_marks(axes[0], annotations)
    apply_crop(axes[0], bounds)
    axes[0].set_xlabel("x (column)")
    axes[0].set_ylabel("y (row)")
    axes[1].axis("off")
    axes[1].text(
        0.5, 0.5, "TIME-DIFFERENCE INFERENCE UNAVAILABLE\n\n" + reason,
        ha="center", va="center", transform=axes[1].transAxes, fontsize=13,
        bbox={"facecolor": "#fff3cd", "edgecolor": "#856404", "pad": 12},
    )
    fig.suptitle(f"{frame['frame_id']} | {frame['timestamp']} | no model inference")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def make_index(
    root: Path, rows: list[dict[str, Any]], threshold: float, run_tag: str,
    roi_radius: float | None, roi_handling: str,
) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["observing_night"])].append(row)
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Explicit time-difference model overlays</title>",
        "<style>body{font-family:sans-serif;margin:2rem}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:1rem}img{max-width:100%;border:1px solid #aaa}code{font-size:.85em}.bad{color:#9c2f00}</style></head><body>",
        "<h1>Manual locations with explicit time-difference model contours</h1>",
        f"<p>Inference input is the signed adjacent-frame difference <code>current - previous</code>, accepted only for a 119–121 s cadence, followed by full-frame MAD normalization. Magenta shows retained score-threshold-{threshold:g} components. Display and detection are restricted to the legacy inspection crop; model support touching rotation padding is excluded. ROI radius: {roi_radius if roi_radius is not None else 'none'}; ROI handling: {html.escape(roi_handling)}.</p>",
    ]
    for night, group in sorted(grouped.items()):
        parts.append(f"<h2>{html.escape(night)}</h2><div class='grid'>")
        for row in sorted(group, key=lambda item: str(item["timestamp"])):
            rel = Path(str(row["overlay_path"])).relative_to(root)
            status = html.escape(str(row["inference_status"]))
            css = " class='bad'" if not status.startswith("created") else ""
            parts.append(
                f"<figure><a href='{html.escape(rel.as_posix())}'><img loading='lazy' src='{html.escape(rel.as_posix())}'></a>"
                f"<figcaption><code>{html.escape(str(row['frame_id']))}</code>: "
                f"{row['model_region_count']} model region(s); <span{css}>{status}</span></figcaption></figure>"
            )
        parts.append("</div>")
    parts.append("</body></html>")
    (root / f"index_model_{run_tag}_timediff.html").write_text("\n".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-annotations", type=Path, required=True)
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--threshold", type=float, default=0.99)
    parser.add_argument("--minimum-area", type=int, default=100)
    parser.add_argument("--maximum-eccentricity", type=float, default=0.95)
    parser.add_argument("--minimum-cadence-seconds", type=float, default=118.5)
    parser.add_argument("--maximum-cadence-seconds", type=float, default=121.5)
    parser.add_argument("--roi-radius", type=float)
    parser.add_argument("--roi-center-x", type=float, default=212.5)
    parser.add_argument("--roi-center-y", type=float, default=203.5)
    parser.add_argument("--roi-handling", choices=("none", "reject", "clip"), default="none")
    parser.add_argument("--output-tag")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    if args.roi_handling != "none" and args.roi_radius is None:
        parser.error("--roi-radius is required when --roi-handling is reject or clip")
    if args.roi_radius is not None and args.roi_radius <= 0:
        parser.error("--roi-radius must be positive")
    threshold_tag = f"{round(args.threshold * 100):03d}"
    run_tag = args.output_tag or threshold_tag
    if not run_tag.replace("_", "").replace("-", "").isalnum():
        parser.error("--output-tag may contain only letters, digits, underscores, and hyphens")

    import numpy as np
    import torch
    import xarray as xr
    from scipy.ndimage import rotate

    started = time.time()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    checkpoint_hash = sha256(args.checkpoint)
    cache_spec = {
        "checkpoint_sha256": checkpoint_hash,
        "input": "signed_adjacent_frame_difference_current_minus_previous",
        "normalization": "full-frame MAD: clip(0.5*(x-median)/(4*MAD)+0.5,0,1)",
        "patch_size": 41,
        "stride": 5,
    }
    cache_key = hashlib.sha256(json.dumps(cache_spec, sort_keys=True).encode()).hexdigest()[:16]
    root = args.output_root.resolve()
    cache_root = root / "score_cache_model_timediff" / cache_key
    frames = read_csv(args.frame_manifest)
    annotations = read_csv(args.manual_annotations)
    images = read_csv(args.image_manifest)
    by_annotation: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_night: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in annotations:
        by_annotation[row["frame_id"]].append(row)
    for row in images:
        by_night[row["observing_night_id"]].append(row)
    predecessor: dict[str, dict[str, str] | None] = {}
    for night_rows in by_night.values():
        night_rows.sort(key=lambda row: row["timestamp"])
        for index, row in enumerate(night_rows):
            predecessor[row["image_id"]] = night_rows[index - 1] if index else None

    model = _load_model(args.checkpoint.resolve(), device)
    frame_rows: list[dict[str, Any]] = []
    detection_rows: list[dict[str, Any]] = []
    for number, frame in enumerate(frames, 1):
        frame_id = frame["frame_id"]
        marks = by_annotation[frame_id]
        current_path = Path(frame["source_filename"])
        with xr.open_dataset(current_path, engine="netcdf4") as dataset:
            current_unrotated = np.squeeze(dataset["IMAGEDATA0"].values).astype(float)
        current = rotate(current_unrotated, 90, reshape=False)
        valid_support, display_footprint, crop_bounds = valid_model_support(
            current_unrotated.shape, current.shape
        )
        previous = predecessor.get(frame_id)
        cadence_seconds = None
        reason = ""
        if previous is None:
            reason = "No preceding archive frame exists within this observing night."
        else:
            cadence_seconds = (
                datetime.fromisoformat(frame["timestamp"]) - datetime.fromisoformat(previous["timestamp"])
            ).total_seconds()
            if not args.minimum_cadence_seconds <= cadence_seconds <= args.maximum_cadence_seconds:
                reason = (
                    f"Preceding available frame is {cadence_seconds:.0f} s earlier; required range is "
                    f"{args.minimum_cadence_seconds:g}–{args.maximum_cadence_seconds:g} s."
                )

        output = root / f"marked_frames_model_{run_tag}_timediff" / frame["year"] / f"{frame_id}.png"
        regions: list[dict[str, Any]] = []
        score_cache_path = ""
        if reason:
            render_unavailable(current, marks, frame, reason, display_footprint, crop_bounds, output)
            status = "unavailable_invalid_predecessor"
        else:
            assert previous is not None and cadence_seconds is not None
            previous_path = Path(previous["source_filename"])
            with xr.open_dataset(previous_path, engine="netcdf4") as dataset:
                previous_unrotated = np.squeeze(dataset["IMAGEDATA0"].values).astype(float)
            if previous_unrotated.shape != current_unrotated.shape:
                raise ValueError(
                    f"shape mismatch for {frame_id}: {current_unrotated.shape} vs {previous_unrotated.shape}"
                )
            difference = rotate(current_unrotated - previous_unrotated, 90, reshape=False)
            cache_path = cache_root / frame["observing_night"] / f"{frame_id}.npz"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            if cache_path.exists():
                with np.load(cache_path) as stored:
                    score_grid = stored["score_grid"]
                cache_status = "hit"
            else:
                score_grid = infer_score_grid(difference, model, device, args.batch_size)
                temporary = cache_path.with_suffix(".npz.tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, score_grid=score_grid)
                temporary.replace(cache_path)
                cache_status = "miss"
            full_score = smooth_hamming(score_grid, *difference.shape)
            roi = None
            roi_spec = None
            if args.roi_radius is not None:
                roi_y, roi_x = np.indices(difference.shape)
                roi = (
                    (roi_x - args.roi_center_x) ** 2 + (roi_y - args.roi_center_y) ** 2
                    <= args.roi_radius**2
                )
                roi_spec = {
                    "radius": args.roi_radius,
                    "center_x": args.roi_center_x,
                    "center_y": args.roi_center_y,
                }
            regions = extract_regions(
                full_score, valid_support, args.threshold, args.minimum_area,
                args.maximum_eccentricity, roi=roi, roi_handling=args.roi_handling,
            )
            positive_windows = int(np.count_nonzero(score_grid > args.threshold))
            for region_index, region in enumerate(regions):
                identifier = "timediff_detection_" + hashlib.sha256(
                    f"{frame_id}|{previous['image_id']}|{args.threshold}|{run_tag}|{region_index}".encode()
                ).hexdigest()[:14]
                detection_rows.append(
                    {
                        "frame_detection_id": identifier,
                        "frame_id": frame_id,
                        "timestamp": frame["timestamp"],
                        "observing_night": frame["observing_night"],
                        "source_filename": str(current_path.resolve()),
                        "previous_frame_id": previous["image_id"],
                        "previous_timestamp": previous["timestamp"],
                        "previous_source_filename": str(previous_path.resolve()),
                        "cadence_seconds": cadence_seconds,
                        "difference_definition": "current_IMAGEDATA0 - previous_IMAGEDATA0",
                        "centroid_x": region["centroid_x"],
                        "centroid_y": region["centroid_y"],
                        "bbox_xmin": region["bbox_xmin"],
                        "bbox_ymin": region["bbox_ymin"],
                        "bbox_xmax": region["bbox_xmax"],
                        "bbox_ymax": region["bbox_ymax"],
                        "mask_rle": json.dumps({"shape": list(difference.shape), "runs": rle(region["mask"])}),
                        "area_pixels": region["area_pixels"],
                        "eccentricity": region["eccentricity"],
                        "preclip_area_pixels": region["preclip_area_pixels"],
                        "preclip_eccentricity": region["preclip_eccentricity"],
                        "max_score": region["max_score"],
                        "mean_score": region["mean_score"],
                        "number_positive_windows": positive_windows,
                        "score_cache_path": str(cache_path.resolve()),
                        "image_width": difference.shape[1],
                        "image_height": difference.shape[0],
                    }
                )
            render_valid(
                current, difference, marks, regions, frame, previous, cadence_seconds,
                display_footprint, crop_bounds, output, args.threshold, roi_spec,
            )
            status = f"created_cache_{cache_status}"
            score_cache_path = str(cache_path.resolve())

        frame_rows.append(
            {
                "frame_id": frame_id,
                "timestamp": frame["timestamp"],
                "observing_night": frame["observing_night"],
                "year": frame["year"],
                "manual_annotation_count": len(marks),
                "model_region_count": len(regions),
                "previous_frame_id": previous["image_id"] if previous else "",
                "previous_timestamp": previous["timestamp"] if previous else "",
                "cadence_seconds": cadence_seconds if cadence_seconds is not None else "",
                "difference_definition": "current_IMAGEDATA0 - previous_IMAGEDATA0",
                "valid_model_support_pixels": int(valid_support.sum()),
                "legacy_crop_bounds_xmin_xmax_ymin_ymax": json.dumps(list(crop_bounds)),
                "score_cache_path": score_cache_path,
                "overlay_path": str(output.resolve()),
                "inference_status": status,
                "exclusion_reason": reason,
            }
        )
        if number % 25 == 0 or number == len(frames):
            print(f"processed {number}/{len(frames)} frames", flush=True)

    frame_manifest = root / f"model_{run_tag}_timediff_overlay_manifest.csv"
    detection_catalog = root / f"model_{run_tag}_timediff_detections.csv"
    write_csv(frame_manifest, frame_rows)
    detection_fields = list(detection_rows[0]) if detection_rows else []
    write_csv(detection_catalog, detection_rows, detection_fields)
    make_index(root, frame_rows, args.threshold, run_tag, args.roi_radius, args.roi_handling)
    usable = sum(row["inference_status"].startswith("created") for row in frame_rows)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE_EXPLICIT_TIME_DIFFERENCE_CONTOUR_INFERENCE",
        "input_representation": {
            "definition": "signed current-minus-previous difference of archived IMAGEDATA0 arrays",
            "formula": "D_t = IMAGEDATA0_t - IMAGEDATA0_(t-1)",
            "pre_rotation": True,
            "accepted_cadence_seconds": [args.minimum_cadence_seconds, args.maximum_cadence_seconds],
            "normalization": cache_spec["normalization"],
            "upstream_IMAGEDATA0_raw_vs_preprocessed_status": "unverified; this run applies an explicit adjacent-frame difference",
            "boundary_handling": {
                "display_crop": "legacy yellow data-coverage frame from plot_classified.py",
                "crop_bounds_xmin_xmax_ymin_ymax": list(legacy_inspection_bounds((408, 426))),
                "detection_support": "crop intersected with a 41x41 erosion of the rotated source-array footprint",
                "component_boundary_rule": "discard the entire connected component if it crosses or touches the admissible-support boundary; never clip a contour",
                "purpose": "exclude interpolated score-map edges and any model window touching rotation padding",
            },
        },
        "model": {
            "architecture": "RippleSEModel(num_classes=2)",
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_hash,
            "ripple_score": "softmax class index 1",
            "patch_size": 41,
            "stride": 5,
            "threshold_rule": f"interpolated_smoothed_score > {args.threshold}",
            "minimum_component_area": args.minimum_area,
            "maximum_component_eccentricity": args.maximum_eccentricity,
            "connectivity": 8,
            "roi": {
                "radius_pixels": args.roi_radius,
                "center_xy": [args.roi_center_x, args.roi_center_y],
                "handling": args.roi_handling,
                "filter_order": "area and eccentricity measured on original connected component before ROI handling",
            },
        },
        "cache": {"key": cache_key, "specification": cache_spec, "root": str(cache_root.resolve())},
        "inputs": {
            "manual_annotations": {"path": str(args.manual_annotations.resolve()), "sha256": sha256(args.manual_annotations)},
            "frame_manifest": {"path": str(args.frame_manifest.resolve()), "sha256": sha256(args.frame_manifest)},
            "image_manifest": {"path": str(args.image_manifest.resolve()), "sha256": sha256(args.image_manifest)},
        },
        "outputs": {
            "overlay_directory": str((root / f"marked_frames_model_{run_tag}_timediff").resolve()),
            "overlay_manifest": str(frame_manifest.resolve()),
            "detection_catalog": str(detection_catalog.resolve()),
            "html_index": str((root / f"index_model_{run_tag}_timediff.html").resolve()),
        },
        "marked_frames": len(frame_rows),
        "frames_with_valid_two_minute_predecessor": usable,
        "frames_without_valid_two_minute_predecessor": len(frame_rows) - usable,
        "frames_with_model_regions": sum(int(row["model_region_count"]) > 0 for row in frame_rows),
        "retained_model_regions": len(detection_rows),
        "device": device,
        "runtime_seconds": time.time() - started,
    }
    (root / f"model_{run_tag}_timediff_run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
