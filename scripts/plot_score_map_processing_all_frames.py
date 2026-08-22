#!/usr/bin/env python3
"""Generate score-map processing diagnostics for every canonical cached frame."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--patch-size", type=int, default=41)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--image-height", type=int, default=408)
    parser.add_argument("--image-width", type=int, default=426)
    parser.add_argument("--roi-radius", type=float, default=100.0)
    parser.add_argument("--roi-center-x", type=float, default=212.5)
    parser.add_argument("--roi-center-y", type=float, default=203.5)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate complete outputs instead of validating and preserving them.",
    )
    return parser.parse_args()


def write_status(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "frame_id",
        "timestamp",
        "observing_night",
        "year",
        "input_inference_status",
        "batch_status",
        "reason",
        "png_path",
        "pdf_path",
        "json_path",
        "manual_annotation_count",
        "pre_filter_connected_components",
        "retained_model_region_count",
        "runtime_seconds",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["timestamp"], row["frame_id"])))
    temporary.replace(path)


def valid_existing(frame_id: str, png: Path, pdf: Path, sidecar: Path) -> dict[str, Any] | None:
    if not (png.is_file() and pdf.is_file() and sidecar.is_file()):
        return None
    try:
        metadata = json.loads(sidecar.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    required = {
        "frame_id": frame_id,
        "raw_score_grid_shape": [74, 78],
        "interpolated_shape": [408, 426],
        "smoothed_shape": [408, 426],
        "threshold_rule": "smoothed model score > 0.95",
    }
    if any(metadata.get(key) != value for key, value in required.items()):
        return None
    return metadata


def render_one(task: dict[str, Any]) -> dict[str, Any]:
    started = time.time()
    row = task["row"]
    png = Path(task["png"])
    pdf = png.with_suffix(".pdf")
    sidecar = png.with_suffix(".json")
    if not task["overwrite"]:
        metadata = valid_existing(row["frame_id"], png, pdf, sidecar)
        if metadata is not None:
            return {
                **row,
                "batch_status": "COMPLETE_VALID_EXISTING",
                "reason": "",
                "png_path": str(png.resolve()),
                "pdf_path": str(pdf.resolve()),
                "json_path": str(sidecar.resolve()),
                "manual_annotation_count": metadata["manual_annotation_count"],
                "pre_filter_connected_components": metadata["pre_filter_connected_components"],
                "retained_model_region_count": metadata["retained_model_region_count"],
                "runtime_seconds": time.time() - started,
            }

    png.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        task["plot_script"],
        "--frame-manifest",
        task["frame_manifest"],
        "--run-manifest",
        task["run_manifest"],
        "--frame-id",
        row["frame_id"],
        "--output",
        str(png),
        "--threshold",
        str(task["threshold"]),
        "--patch-size",
        str(task["patch_size"]),
        "--stride",
        str(task["stride"]),
        "--image-height",
        str(task["image_height"]),
        "--image-width",
        str(task["image_width"]),
        "--roi-radius",
        str(task["roi_radius"]),
        "--roi-center-x",
        str(task["roi_center_x"]),
        "--roi-center-y",
        str(task["roi_center_y"]),
    ]
    environment = dict(os.environ)
    environment.setdefault("MPLCONFIGDIR", "/tmp/rrp-score-map-mpl")
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    if completed.returncode:
        return {
            **row,
            "batch_status": "FAILED",
            "reason": completed.stderr[-2000:] or completed.stdout[-2000:],
            "png_path": str(png.resolve()),
            "pdf_path": str(pdf.resolve()),
            "json_path": str(sidecar.resolve()),
            "manual_annotation_count": "",
            "pre_filter_connected_components": "",
            "retained_model_region_count": "",
            "runtime_seconds": time.time() - started,
        }
    metadata = valid_existing(row["frame_id"], png, pdf, sidecar)
    if metadata is None:
        return {
            **row,
            "batch_status": "FAILED_VALIDATION",
            "reason": "renderer completed but output validation failed",
            "png_path": str(png.resolve()),
            "pdf_path": str(pdf.resolve()),
            "json_path": str(sidecar.resolve()),
            "manual_annotation_count": "",
            "pre_filter_connected_components": "",
            "retained_model_region_count": "",
            "runtime_seconds": time.time() - started,
        }
    return {
        **row,
        "batch_status": "COMPLETE_VALID_GENERATED",
        "reason": "",
        "png_path": str(png.resolve()),
        "pdf_path": str(pdf.resolve()),
        "json_path": str(sidecar.resolve()),
        "manual_annotation_count": metadata["manual_annotation_count"],
        "pre_filter_connected_components": metadata["pre_filter_connected_components"],
        "retained_model_region_count": metadata["retained_model_region_count"],
        "runtime_seconds": time.time() - started,
    }


def main() -> None:
    args = parse_args()
    if args.jobs < 1:
        raise ValueError("--jobs must be at least one")
    with args.frame_manifest.open(newline="") as stream:
        frames = list(csv.DictReader(stream))
    output_root = args.output_root.resolve()
    status_path = output_root / "score_map_processing_status.csv"
    plot_script = Path(__file__).with_name("plot_score_map_processing_steps.py").resolve()
    base = {
        "frame_manifest": str(args.frame_manifest.resolve()),
        "run_manifest": str(args.run_manifest.resolve()),
        "plot_script": str(plot_script),
        "threshold": args.threshold,
        "patch_size": args.patch_size,
        "stride": args.stride,
        "image_height": args.image_height,
        "image_width": args.image_width,
        "roi_radius": args.roi_radius,
        "roi_center_x": args.roi_center_x,
        "roi_center_y": args.roi_center_y,
        "overwrite": args.overwrite,
    }
    statuses: list[dict[str, Any]] = []
    tasks = []
    for row in frames:
        common = {
            "frame_id": row["frame_id"],
            "timestamp": row["timestamp"],
            "observing_night": row["observing_night"],
            "year": row["year"],
            "input_inference_status": row["inference_status"],
        }
        if not row["inference_status"].startswith("created") or not Path(
            row["score_cache_path"]
        ).is_file():
            statuses.append(
                {
                    **common,
                    "batch_status": "UNAVAILABLE",
                    "reason": row["exclusion_reason"] or "cached score grid unavailable",
                    "png_path": "",
                    "pdf_path": "",
                    "json_path": "",
                    "manual_annotation_count": row["manual_annotation_count"],
                    "pre_filter_connected_components": "",
                    "retained_model_region_count": "",
                    "runtime_seconds": 0.0,
                }
            )
            continue
        png = (
            output_root
            / row["year"]
            / row["observing_night"]
            / f"{row['frame_id']}.png"
        )
        tasks.append({"row": common, "png": str(png), **base})

    output_root.mkdir(parents=True, exist_ok=True)
    write_status(status_path, statuses)
    completed_count = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(render_one, task) for task in tasks]
        for future in as_completed(futures):
            statuses.append(future.result())
            completed_count += 1
            if completed_count % 10 == 0 or completed_count == len(tasks):
                write_status(status_path, statuses)
                generated = sum(
                    row["batch_status"].startswith("COMPLETE_VALID") for row in statuses
                )
                failed = sum(row["batch_status"].startswith("FAILED") for row in statuses)
                print(
                    f"processed {completed_count}/{len(tasks)} cached frames; "
                    f"complete={generated}, failed={failed}",
                    flush=True,
                )
    write_status(status_path, statuses)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            "COMPLETE"
            if not any(row["batch_status"].startswith("FAILED") for row in statuses)
            else "COMPLETE_WITH_FAILURES"
        ),
        "frame_manifest": str(args.frame_manifest.resolve()),
        "run_manifest": str(args.run_manifest.resolve()),
        "plot_script": str(plot_script),
        "manifest_frames": len(frames),
        "complete_valid_frames": sum(
            row["batch_status"].startswith("COMPLETE_VALID") for row in statuses
        ),
        "unavailable_frames": sum(row["batch_status"] == "UNAVAILABLE" for row in statuses),
        "failed_frames": sum(
            row["batch_status"].startswith("FAILED") for row in statuses
        ),
        "style": {
            "pre_filter_contour_linewidth": 0.7,
            "retained_region_contour_linewidth": 1.0,
            "retained_region_centroid_marker": "star",
        },
        "output_root": str(output_root),
        "status_manifest": str(status_path.resolve()),
    }
    (output_root / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
