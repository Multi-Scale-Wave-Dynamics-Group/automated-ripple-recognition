#!/usr/bin/env python3
"""Overlay exact retained model-component contours on manual-location frames."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
from typing import Any

from mark_manual_locations import add_marks, display_limits, mad_display


MODEL_COLOR = "#FF4FD8"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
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
        start, length = int(start), int(length)
        if start < 0 or length < 1 or start + length > flat.size:
            raise ValueError(f"invalid RLE run ({start}, {length}) for shape {shape}")
        flat[start : start + length] = True
    return flat.reshape(shape)


def add_model_regions(axis, detections: list[dict[str, str]], image_shape: tuple[int, int]) -> None:
    for row in detections:
        mask = decode_rle(row["mask_rle"])
        if mask.shape != image_shape:
            raise ValueError(
                f"{row['frame_detection_id']} mask shape {mask.shape} != image shape {image_shape}"
            )
        axis.contour(
            mask.astype(float),
            levels=[0.5],
            colors=[MODEL_COLOR],
            linewidths=1.6,
        )
        axis.scatter(
            [float(row["centroid_x"])],
            [float(row["centroid_y"])],
            marker="D",
            facecolors="none",
            edgecolors=MODEL_COLOR,
            s=38,
            linewidths=1.4,
        )


def render_frame(
    image,
    annotations: list[dict[str, str]],
    detections: list[dict[str, str]],
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    mad = mad_display(image)
    low, high = display_limits(image)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8), constrained_layout=True)
    axes[0].imshow(image, cmap="gray", origin="upper", vmin=low, vmax=high)
    axes[0].set_title("Rotated archive image")
    axes[1].imshow(mad, cmap="gray", origin="upper", vmin=0, vmax=1)
    axes[1].set_title("MAD display")
    for axis in axes:
        add_model_regions(axis, detections, image.shape)
        add_marks(axis, annotations)
        axis.set_xlim(-0.5, image.shape[1] - 0.5)
        axis.set_ylim(image.shape[0] - 0.5, -0.5)
        axis.set_xlabel("x (column)")
        axis.set_ylabel("y (row)")

    legend = [
        Line2D([], [], color="#FFCC00", marker="+", linestyle="None", markersize=9,
               markeredgewidth=1.8, label="manual center"),
        Patch(facecolor="none", edgecolor="#00FFFF", linewidth=1.5,
              label="manual 41x41 support"),
        Line2D([], [], color=MODEL_COLOR, linewidth=1.6, marker="D",
               markerfacecolor="none", markersize=5, label="model retained region (threshold 0.99)"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, framealpha=0.9)
    row = annotations[0]
    fig.suptitle(
        f"{row['frame_id']} | {row['timestamp']} | "
        f"{len(annotations)} manual annotation(s), {len(detections)} model region(s)"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def make_index(output_root: Path, frame_rows: list[dict[str, Any]]) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in frame_rows:
        grouped[str(row["observing_night"])].append(row)
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Manual/model location overlay</title>",
        "<style>body{font-family:sans-serif;margin:2rem}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:1rem}img{max-width:100%;border:1px solid #aaa}code{font-size:.85em}</style></head><body>",
        "<h1>Manual locations with model 0.99 contours</h1>",
        "<p>Yellow crosses and cyan squares show manual centers/supports. Magenta contours and diamonds show exact retained model components and their centroids at the 0.99 score threshold.</p>",
    ]
    for night, rows in sorted(grouped.items()):
        parts.append(f"<h2>{html.escape(night)}</h2><div class='grid'>")
        for row in sorted(rows, key=lambda item: str(item["timestamp"])):
            rel = Path(str(row["overlay_path"])).relative_to(output_root)
            parts.append(
                f"<figure><a href='{html.escape(rel.as_posix())}'><img loading='lazy' src='{html.escape(rel.as_posix())}'></a>"
                f"<figcaption><code>{html.escape(str(row['frame_id']))}</code> "
                f"({row['manual_annotation_count']} manual, {row['model_region_count']} model)</figcaption></figure>"
            )
        parts.append("</div>")
    parts.append("</body></html>")
    (output_root / "index_model_099.html").write_text("\n".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-annotations", type=Path, required=True)
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--model-detections", type=Path, required=True)
    parser.add_argument("--build-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    import numpy as np
    from scipy.ndimage import rotate
    import xarray as xr

    build = json.loads(args.build_manifest.read_text())
    frame_config = build["configuration"]["frame_detection"]
    threshold = float(frame_config["model_score_threshold"])
    if threshold != 0.99:
        raise ValueError(f"expected model threshold 0.99, found {threshold}")

    annotations = read_csv(args.manual_annotations)
    frame_catalog = read_csv(args.frame_manifest)
    detections = read_csv(args.model_detections)
    annotations_by_frame: dict[str, list[dict[str, str]]] = defaultdict(list)
    detections_by_frame: dict[str, list[dict[str, str]]] = defaultdict(list)
    requested_frames = {row["frame_id"] for row in frame_catalog}
    for row in annotations:
        if row["frame_id"] in requested_frames:
            annotations_by_frame[row["frame_id"]].append(row)
    for row in detections:
        if row["frame_id"] in requested_frames:
            detections_by_frame[row["frame_id"]].append(row)

    if len(frame_catalog) != 469 or len(annotations) != 725:
        raise ValueError(
            f"expected 469 frames and 725 annotations, found {len(frame_catalog)} and {len(annotations)}"
        )
    missing_annotations = requested_frames - annotations_by_frame.keys()
    if missing_annotations:
        raise ValueError(f"frames without manual annotations: {sorted(missing_annotations)}")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    overlay_rows: list[dict[str, Any]] = []
    subset_rows: list[dict[str, Any]] = []
    for frame_number, frame in enumerate(frame_catalog, 1):
        frame_id = frame["frame_id"]
        manual = annotations_by_frame[frame_id]
        model = detections_by_frame[frame_id]
        source = Path(frame["source_filename"])
        with xr.open_dataset(source, engine="netcdf4") as dataset:
            image = rotate(np.squeeze(dataset["IMAGEDATA0"].values), 90, reshape=False)
        output = output_root / "marked_frames_model_099" / frame["year"] / f"{frame_id}.png"
        render_frame(image, manual, model, output)
        model_areas = [int(row["area_pixels"]) for row in model]
        model_scores = [float(row["max_score"]) for row in model]
        overlay_rows.append(
            {
                "frame_id": frame_id,
                "timestamp": frame["timestamp"],
                "observing_night": frame["observing_night"],
                "year": frame["year"],
                "manual_annotation_count": len(manual),
                "model_region_count": len(model),
                "model_area_pixels_total": sum(model_areas),
                "maximum_model_score": max(model_scores) if model_scores else "",
                "model_detection_ids": ";".join(row["frame_detection_id"] for row in model),
                "source_filename": str(source.resolve()),
                "overlay_path": str(output),
                "overlay_status": "created",
            }
        )
        subset_rows.extend(model)
        if frame_number % 25 == 0 or frame_number == len(frame_catalog):
            print(f"rendered {frame_number}/{len(frame_catalog)} frames", flush=True)

    overlay_manifest = output_root / "model_099_overlay_manifest.csv"
    subset_catalog = output_root / "model_099_detections_on_manual_frames.csv"
    write_csv(overlay_manifest, overlay_rows)
    write_csv(subset_catalog, subset_rows)
    make_index(output_root, overlay_rows)
    frames_with_model = sum(int(row["model_region_count"]) > 0 for row in overlay_rows)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE_MANUAL_MODEL_099_OVERLAY_PACKAGE",
        "model_score_threshold": threshold,
        "model_region_definition": {
            "score_map": frame_config["score_map_reconstruction_method"],
            "connected_components": frame_config["within_frame_clustering_method"],
            "minimum_cluster_area": frame_config["minimum_cluster_area"],
            "maximum_eccentricity": frame_config["maximum_eccentricity"],
            "field_of_view_mask": frame_config["valid_field_of_view_mask"],
            "contour_source": "exact embedded mask_rle for each retained component",
        },
        "inputs": {
            "manual_annotations": {"path": str(args.manual_annotations.resolve()), "sha256": sha256(args.manual_annotations)},
            "frame_manifest": {"path": str(args.frame_manifest.resolve()), "sha256": sha256(args.frame_manifest)},
            "model_detections": {"path": str(args.model_detections.resolve()), "sha256": sha256(args.model_detections)},
            "build_manifest": {"path": str(args.build_manifest.resolve()), "sha256": sha256(args.build_manifest)},
        },
        "outputs": {
            "overlay_directory": str(output_root / "marked_frames_model_099"),
            "overlay_manifest": str(overlay_manifest),
            "model_detection_subset": str(subset_catalog),
            "html_index": str(output_root / "index_model_099.html"),
        },
        "annotated_frames": len(overlay_rows),
        "manual_annotations": sum(int(row["manual_annotation_count"]) for row in overlay_rows),
        "retained_model_regions": len(subset_rows),
        "frames_with_model_regions": frames_with_model,
        "frames_without_model_regions": len(overlay_rows) - frames_with_model,
        "display_orientation": "scipy.ndimage.rotate(IMAGEDATA0,90,reshape=False)",
        "legend": {
            "yellow_plus": "manual center",
            "cyan_square": "manual 41x41 support",
            "magenta_contour": "exact retained model component at threshold 0.99",
            "magenta_diamond": "model component centroid",
        },
    }
    manifest_path = output_root / "model_099_run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
