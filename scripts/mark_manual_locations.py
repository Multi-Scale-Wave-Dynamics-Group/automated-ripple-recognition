#!/usr/bin/env python3
"""Create manual-only location overlays from the audited DAT-derived catalog."""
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


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    path.parent.mkdir(parents=True, exist_ok=True)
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


def crop_at(image, x: float, y: float, size: int = 121):
    import numpy as np

    half = size // 2
    x0 = int(round(x)) - half
    y0 = int(round(y)) - half
    result = np.full((size, size), np.nan, dtype=float)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(image.shape[1], x0 + size), min(image.shape[0], y0 + size)
    if sx1 > sx0 and sy1 > sy0:
        result[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = image[sy0:sy1, sx0:sx1]
    return result, x - x0, y - y0


def display_limits(image) -> tuple[float, float]:
    import numpy as np

    finite = image[np.isfinite(image)]
    if not finite.size:
        return 0.0, 1.0
    low, high = np.percentile(finite, [1, 99])
    if not high > low:
        low, high = float(finite.min()), float(finite.max())
    if not high > low:
        high = low + 1.0
    return float(low), float(high)


def mad_display(image):
    import numpy as np

    finite = image[np.isfinite(image)]
    if not finite.size:
        return np.zeros_like(image, dtype=float)
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    if mad <= 0:
        return np.zeros_like(image, dtype=float)
    return np.clip((image - median) / (8.0 * mad) + 0.5, 0, 1)


def add_marks(axis, annotations: list[dict[str, str]], x_offset: float = 0, y_offset: float = 0) -> None:
    from matplotlib.patches import Rectangle

    for index, row in enumerate(annotations, 1):
        x = float(row["centroid_x"]) - x_offset
        y = float(row["centroid_y"]) - y_offset
        axis.add_patch(
            Rectangle(
                (x - 20.5, y - 20.5),
                41,
                41,
                fill=False,
                edgecolor="#00FFFF",
                linewidth=1.5,
            )
        )
        axis.scatter([x], [y], marker="+", color="#FFCC00", s=85, linewidths=1.8)
        axis.text(
            x + 5,
            y - 5,
            f"M{index}",
            color="white",
            fontsize=8,
            weight="bold",
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 1},
        )


def render_frame(image, annotations: list[dict[str, str]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mad = mad_display(image)
    low, high = display_limits(image)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), constrained_layout=True)
    axes[0].imshow(image, cmap="gray", origin="upper", vmin=low, vmax=high)
    axes[0].set_title("Rotated archive image")
    axes[1].imshow(mad, cmap="gray", origin="upper", vmin=0, vmax=1)
    axes[1].set_title("MAD display")
    for axis in axes:
        add_marks(axis, annotations)
        axis.set_xlim(-0.5, image.shape[1] - 0.5)
        axis.set_ylim(image.shape[0] - 0.5, -0.5)
        axis.set_xlabel("x (column)")
        axis.set_ylabel("y (row)")
    row = annotations[0]
    fig.suptitle(
        f"{row['frame_id']} | {row['timestamp']} | {len(annotations)} manual annotation(s)\n"
        "yellow +=corrected center; cyan box=41x41 support"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def render_crop(image, annotation: dict[str, str], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y = float(annotation["centroid_x"]), float(annotation["centroid_y"])
    raw, local_x, local_y = crop_at(image, x, y)
    mad, _, _ = crop_at(mad_display(image), x, y)
    low, high = display_limits(raw)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), constrained_layout=True)
    axes[0].imshow(raw, cmap="gray", origin="upper", vmin=low, vmax=high)
    axes[0].set_title("Raw crop")
    axes[1].imshow(mad, cmap="gray", origin="upper", vmin=0, vmax=1)
    axes[1].set_title("MAD crop")
    local = [{**annotation, "centroid_x": str(local_x), "centroid_y": str(local_y)}]
    for axis in axes:
        add_marks(axis, local)
        axis.set_xlim(-0.5, raw.shape[1] - 0.5)
        axis.set_ylim(raw.shape[0] - 0.5, -0.5)
        axis.set_axis_off()
    fig.suptitle(
        f"{annotation['manual_annotation_id']} | source=({annotation['source_x']}, {annotation['source_y']}) "
        f"-> display=({x:.1f}, {y:.1f})"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def make_index(output: Path, frames: list[dict[str, Any]]) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in frames:
        grouped[str(row["observing_night"])].append(row)
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Manual location validation</title>",
        "<style>body{font-family:sans-serif;margin:2rem} .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:1rem} img{max-width:100%;border:1px solid #aaa} code{font-size:.85em}</style></head><body>",
        "<h1>Manual location validation</h1>",
        "<p>Yellow crosses mark corrected manual centers; cyan squares mark 41x41 support boxes. No model output is shown.</p>",
    ]
    for night, rows in sorted(grouped.items()):
        parts.append(f"<h2>{html.escape(night)}</h2><div class='grid'>")
        for row in sorted(rows, key=lambda item: str(item["timestamp"])):
            rel = Path(str(row["frame_overlay_path"])).relative_to(output)
            parts.append(
                f"<figure><a href='{html.escape(rel.as_posix())}'><img loading='lazy' src='{html.escape(rel.as_posix())}'></a>"
                f"<figcaption><code>{html.escape(str(row['frame_id']))}</code> ({row['manual_annotation_count']} marks)</figcaption></figure>"
            )
        parts.append("</div>")
    parts.append("</body></html>")
    (output / "index.html").write_text("\n".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--dat", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import numpy as np
    from scipy.ndimage import rotate
    import xarray as xr

    annotations = read_csv(args.annotations)
    valid = [row for row in annotations if row["in_bounds"].lower() == "true"]
    dat_paths = {path.resolve() for path in args.dat}
    catalog_paths = {Path(row["source_catalog"]).resolve() for row in valid}
    if catalog_paths != dat_paths:
        raise ValueError(f"annotation sources do not match requested DAT files: {catalog_paths} != {dat_paths}")
    if len(valid) != 725:
        raise ValueError(f"expected 725 valid annotations, found {len(valid)}")

    by_frame: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in valid:
        row["year"] = row["timestamp"][:4]
        by_frame[row["frame_id"]].append(row)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    annotation_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []

    for frame_number, (frame_id, rows) in enumerate(sorted(by_frame.items()), 1):
        source = Path(rows[0]["source_filename"])
        with xr.open_dataset(source, engine="netcdf4") as dataset:
            image = rotate(np.squeeze(dataset["IMAGEDATA0"].values), 90, reshape=False)
        frame_path = output / "marked_frames" / str(rows[0]["year"]) / f"{frame_id}.png"
        render_frame(image, rows, frame_path)
        for row in rows:
            crop_path = output / "marked_crops" / str(row["year"]) / f"{row['manual_annotation_id']}.png"
            render_crop(image, row, crop_path)
            annotation_rows.append(
                {
                    **row,
                    "frame_overlay_path": str(frame_path),
                    "crop_overlay_path": str(crop_path),
                    "overlay_status": "created",
                }
            )
        frame_rows.append(
            {
                "frame_id": frame_id,
                "timestamp": rows[0]["timestamp"],
                "observing_night": rows[0]["observing_night"],
                "year": rows[0]["year"],
                "manual_annotation_count": len(rows),
                "source_filename": str(source),
                "frame_overlay_path": str(frame_path),
                "overlay_status": "created",
            }
        )
        if frame_number % 25 == 0 or frame_number == len(by_frame):
            print(f"rendered {frame_number}/{len(by_frame)} frames", flush=True)

    write_csv(output / "manual_location_overlay_manifest.csv", annotation_rows)
    write_csv(output / "frame_overlay_manifest.csv", frame_rows)
    make_index(output, frame_rows)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE_MANUAL_LOCATION_OVERLAY_PACKAGE",
        "annotation_catalog": str(args.annotations.resolve()),
        "annotation_catalog_sha256": sha256(args.annotations),
        "source_dat_files": [
            {"path": str(path.resolve()), "sha256": sha256(path)} for path in args.dat
        ],
        "manual_annotations": len(annotation_rows),
        "annotated_frames": len(frame_rows),
        "coordinate_transform": "x=image_width-source_y; y=image_width-source_x",
        "display_orientation": "scipy.ndimage.rotate(IMAGEDATA0,90,reshape=False)",
        "marker": "yellow plus at annotation center",
        "support": "cyan 41x41 box centered on annotation",
        "model_information_shown": False,
        "limitations": [
            "marks reproduce catalog locations but do not independently prove morphology",
            "41x41 boxes are annotation supports, not segmentation masks",
            "physical coordinates require a separately validated projection",
        ],
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
