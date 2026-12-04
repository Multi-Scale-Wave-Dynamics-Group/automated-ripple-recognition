#!/usr/bin/env python3
"""Plot raw, interpolated, and Hamming-smoothed full-frame model-score maps."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument(
        "--run-manifest",
        type=Path,
        required=True,
        help="Canonical inference run manifest used to resolve image and annotation inputs.",
    )
    parser.add_argument("--frame-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--patch-size", type=int, default=41)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--image-height", type=int, default=408)
    parser.add_argument("--image-width", type=int, default=426)
    parser.add_argument("--roi-radius", type=float, default=100.0)
    parser.add_argument("--roi-center-x", type=float, default=212.5)
    parser.add_argument("--roi-center-y", type=float, default=203.5)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def interpolate_score_grid(
    score_grid, height: int, width: int, patch_size: int, stride: int
):
    """Reproduce the linear-interpolation stage used before Hamming smoothing."""
    import numpy as np

    ny, nx = score_grid.shape
    # These are one-based coordinates, matching smooth_hamming().
    x = np.arange(nx) * stride + (patch_size + 1) / 2
    y = np.arange(ny) * stride + (patch_size + 1) / 2
    vertical = np.column_stack(
        [
            np.interp(np.arange(1, height + 1), y, score_grid[:, column])
            for column in range(nx)
        ]
    )
    return np.vstack(
        [
            np.interp(np.arange(1, width + 1), x, vertical[row])
            for row in range(height)
        ]
    )


def decode_rle_mask(payload: str):
    """Decode the row-major run-length mask stored in the detection catalog."""
    import numpy as np

    encoded = json.loads(payload)
    mask = np.zeros(int(np.prod(encoded["shape"])), dtype=bool)
    for start, length in encoded["runs"]:
        mask[int(start) : int(start) + int(length)] = True
    return mask.reshape(encoded["shape"])


def main() -> None:
    args = parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch
    import numpy as np
    from scipy.ndimage import rotate
    from skimage.measure import label, regionprops
    import xarray as xr

    from ripple_rebuttal.manual_validation import smooth_hamming
    from scripts.mark_manual_locations import add_marks, mad_display

    with args.frame_manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    matches = [row for row in rows if row["frame_id"] == args.frame_id]
    if len(matches) != 1:
        raise ValueError(f"expected one manifest row for {args.frame_id}; found {len(matches)}")
    frame = matches[0]
    if not frame["inference_status"].startswith("created"):
        raise ValueError(f"inference is unavailable for {args.frame_id}")

    run_manifest = json.loads(args.run_manifest.read_text())
    annotation_path = Path(run_manifest["inputs"]["manual_annotations"]["path"])
    image_manifest_path = Path(run_manifest["inputs"]["image_manifest"]["path"])
    detection_path = Path(run_manifest["outputs"]["detection_catalog"])
    with annotation_path.open(newline="") as stream:
        annotations = [
            row for row in csv.DictReader(stream) if row["frame_id"] == args.frame_id
        ]
    with image_manifest_path.open(newline="") as stream:
        image_rows = {row["image_id"]: row for row in csv.DictReader(stream)}
    with detection_path.open(newline="") as stream:
        retained_regions = [
            row for row in csv.DictReader(stream) if row["frame_id"] == args.frame_id
        ]
    if args.frame_id not in image_rows:
        raise ValueError(f"{args.frame_id} is absent from {image_manifest_path}")
    previous_id = frame["previous_frame_id"]
    if previous_id not in image_rows:
        raise ValueError(f"predecessor {previous_id} is absent from {image_manifest_path}")
    current_path = Path(image_rows[args.frame_id]["source_filename"])
    previous_path = Path(image_rows[previous_id]["source_filename"])
    with xr.open_dataset(current_path, engine="netcdf4") as dataset:
        current_unrotated = np.squeeze(dataset["IMAGEDATA0"].values).astype(float)
    with xr.open_dataset(previous_path, engine="netcdf4") as dataset:
        previous_unrotated = np.squeeze(dataset["IMAGEDATA0"].values).astype(float)
    if current_unrotated.shape != previous_unrotated.shape:
        raise ValueError(
            f"source shape mismatch: {current_unrotated.shape} != {previous_unrotated.shape}"
        )
    difference = rotate(
        current_unrotated - previous_unrotated, 90, reshape=False
    )
    normalized_difference = mad_display(difference)

    cache_path = Path(frame["score_cache_path"])
    with np.load(cache_path) as stored:
        raw = stored["score_grid"]
    expected_shape = (
        (args.image_height - args.patch_size) // args.stride + 1,
        (args.image_width - args.patch_size) // args.stride + 1,
    )
    if raw.shape != expected_shape:
        raise ValueError(f"score-grid shape {raw.shape} != expected {expected_shape}")

    interpolated = interpolate_score_grid(
        raw, args.image_height, args.image_width, args.patch_size, args.stride
    )
    smoothed = smooth_hamming(
        raw, args.image_height, args.image_width, args.patch_size, args.stride
    )
    positive = smoothed > args.threshold
    components = label(positive, connectivity=2)
    properties = regionprops(components, intensity_image=smoothed)

    figure, axes = plt.subplots(1, 4, figsize=(24, 6.2), constrained_layout=True)
    images = [
        axes[0].imshow(raw, origin="upper", cmap="viridis", vmin=0, vmax=1, aspect="auto"),
        axes[1].imshow(
            interpolated, origin="upper", cmap="viridis", vmin=0, vmax=1
        ),
        axes[2].imshow(smoothed, origin="upper", cmap="viridis", vmin=0, vmax=1),
        axes[3].imshow(
            normalized_difference, origin="upper", cmap="gray", vmin=0, vmax=1
        ),
    ]
    axes[0].set_title(
        f"(1) Raw window model-score grid\n{raw.shape[0]} rows × {raw.shape[1]} columns"
    )
    axes[0].set_xlabel("Window-grid column")
    axes[0].set_ylabel("Window-grid row")
    axes[1].set_title(
        f"(2) Linear interpolation\n{interpolated.shape[0]} × {interpolated.shape[1]} pixels"
    )
    axes[1].set_xlabel("Image x (column)")
    axes[1].set_ylabel("Image y (row)")
    axes[2].set_title(
        f"(3) 11-sample separable Hamming smoothing\n"
        f"{len(properties)} eight-connected regions at score > {args.threshold:g}"
    )
    axes[2].set_xlabel("Image x (column)")
    axes[2].set_ylabel("Image y (row)")
    axes[3].set_title(
        f"(4) MAD-normalized signed difference\n"
        f"{len(annotations)} manual support(s), {len(retained_regions)} retained model region(s)"
    )
    axes[3].set_xlabel("Image x (column)")
    axes[3].set_ylabel("Image y (row)")

    palette = [
        "#E69F00",
        "#56B4E9",
        "#009E73",
        "#F0E442",
        "#0072B2",
        "#D55E00",
        "#CC79A7",
        "#999999",
    ]
    component_colors = ListedColormap(["none", *palette])
    display_labels = np.zeros_like(components)
    for index, region in enumerate(properties, 1):
        display_labels[components == region.label] = (index - 1) % len(palette) + 1
    axes[2].imshow(
        np.ma.masked_where(display_labels == 0, display_labels),
        origin="upper",
        cmap=component_colors,
        vmin=0,
        vmax=len(palette),
        alpha=0.23,
        interpolation="none",
    )
    if positive.any():
        axes[2].contour(
            positive.astype(float),
            levels=[0.5],
            colors=["#FF00FF"],
            linewidths=0.7,
        )
        axes[3].contour(
            positive.astype(float),
            levels=[0.5],
            colors=["#FF00FF"],
            linewidths=0.7,
        )
    for index, region in enumerate(properties, 1):
        y, x = region.centroid
        axes[2].text(
            x,
            y,
            f"C{index}",
            color="white",
            fontsize=8,
            ha="center",
            va="center",
            weight="bold",
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 1.5},
        )
    add_marks(axes[3], annotations)
    for index, region in enumerate(retained_regions, 1):
        retained_mask = decode_rle_mask(region["mask_rle"])
        axes[3].contour(
            retained_mask.astype(float),
            levels=[0.5],
            colors=["#FF8C00"],
            linewidths=1.0,
        )
        x = float(region["centroid_x"])
        y = float(region["centroid_y"])
        axes[3].scatter(
            [x],
            [y],
            marker="*",
            facecolors="#FF8C00",
            edgecolors="#FF8C00",
            s=72,
            linewidths=0.8,
        )
        axes[3].text(
            x + 5,
            y + 5,
            f"R{index}",
            color="white",
            fontsize=8,
            weight="bold",
            bbox={"facecolor": "#B34700", "alpha": 0.8, "edgecolor": "none", "pad": 1},
        )
    axes[3].add_patch(
        Circle(
            (args.roi_center_x, args.roi_center_y),
            args.roi_radius,
            fill=False,
            edgecolor="#7CFC00",
            linewidth=1.5,
            linestyle="--",
        )
    )
    axes[3].legend(
        handles=[
            Line2D(
                [], [], color="#FFCC00", marker="+", linestyle="None",
                markersize=9, markeredgewidth=1.8, label="manual center",
            ),
            Patch(
                facecolor="none", edgecolor="#00FFFF", linewidth=1.5,
                label="manual 41×41 support",
            ),
            Line2D(
                [], [], color="#FF00FF", linewidth=0.7,
                label=f"pre-filter score > {args.threshold:g}",
            ),
            Line2D(
                [], [], color="#FF8C00", linewidth=1.0, marker="*",
                markerfacecolor="#FF8C00", markersize=7,
                label="retained model region",
            ),
            Line2D(
                [], [], color="#7CFC00", linewidth=1.5, linestyle="--",
                label=f"radius-{args.roi_radius:g} ROI",
            ),
        ],
        loc="lower right",
        fontsize=7,
        framealpha=0.85,
    )

    for axis, image in zip(axes[:3], images[:3]):
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.035, label="Ripple model score")
    figure.colorbar(
        images[3],
        ax=axes[3],
        fraction=0.046,
        pad=0.035,
        label="MAD-normalized difference",
    )
    figure.suptitle(
        f"{args.frame_id} | strict threshold score > {args.threshold:g}\n"
        "Magenta contours and C labels show pre-filter eight-connected threshold regions",
        fontsize=13,
    )
    figure.text(
        0.5,
        0.005,
        "These are model scores, not calibrated probabilities. Components are shown before area, "
        "eccentricity, valid-support, and radius-100 post-processing.",
        ha="center",
        fontsize=9,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    pdf_path = args.output.with_suffix(".pdf")
    figure.savefig(pdf_path)
    plt.close(figure)

    sidecar = {
        "frame_id": args.frame_id,
        "timestamp": frame["timestamp"],
        "previous_frame_id": previous_id,
        "previous_timestamp": frame["previous_timestamp"],
        "difference_definition": "current_IMAGEDATA0 - previous_IMAGEDATA0, before rotation",
        "normalization": "full-frame MAD: clip((x - median) / (8 * MAD) + 0.5, 0, 1)",
        "current_source_path": str(current_path.resolve()),
        "previous_source_path": str(previous_path.resolve()),
        "manual_annotation_path": str(annotation_path.resolve()),
        "manual_annotation_count": len(annotations),
        "manual_centers_xy": [
            [float(row["centroid_x"]), float(row["centroid_y"])]
            for row in annotations
        ],
        "roi": {
            "radius_pixels": args.roi_radius,
            "center_xy": [args.roi_center_x, args.roi_center_y],
            "shown_on_panel": 4,
        },
        "retained_model_detection_path": str(detection_path.resolve()),
        "retained_model_region_count": len(retained_regions),
        "retained_model_regions": [
            {
                "region_label": f"R{index}",
                "frame_detection_id": row["frame_detection_id"],
                "centroid_xy": [float(row["centroid_x"]), float(row["centroid_y"])],
                "area_pixels_after_roi_clipping": int(row["area_pixels"]),
            }
            for index, row in enumerate(retained_regions, 1)
        ],
        "score_cache_path": str(cache_path.resolve()),
        "score_cache_sha256": sha256(cache_path),
        "raw_score_grid_shape": list(raw.shape),
        "raw_score_grid_values": int(raw.size),
        "interpolated_shape": list(interpolated.shape),
        "smoothed_shape": list(smoothed.shape),
        "patch_size": args.patch_size,
        "stride": args.stride,
        "hamming_kernel_samples": int((args.patch_size - 1) / 4 + 1),
        "threshold_rule": f"smoothed model score > {args.threshold}",
        "connectivity": 8,
        "pre_filter_connected_components": len(properties),
        "component_areas_pixels": [int(region.area) for region in properties],
        "png": str(args.output.resolve()),
        "pdf": str(pdf_path.resolve()),
    }
    args.output.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(json.dumps(sidecar, indent=2))


if __name__ == "__main__":
    main()
