"""Retrospective full-image validation against the 2003/2004 manual catalog."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .events import associate_temporally, event_catalog, event_metrics, match_catalogs
from .utils import file_sha256, git_provenance, package_versions, write_csv, write_json

SEASONS = {"spring": (3, 4, 5), "summer": (6, 7, 8), "autumn": (9, 10, 11), "winter": (12, 1, 2)}
IMAGE_PATTERN = re.compile(r"^(?P<stamp>\d{12})\d*oh_imagedata0\.nc$")


def season(month: int) -> str:
    return next(name for name, months in SEASONS.items() if month in months)


def manual_code(path: Path) -> list[tuple[int, float, float]]:
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) < 3:
            raise ValueError(f"{path}:{line_number}: expected frame code, x, y")
        rows.append((int(float(fields[0])), float(fields[1]), float(fields[2])))
    return rows


def index_images(raw_root: Path, years: list[int]) -> dict[int, Path]:
    index: dict[int, Path] = {}
    for year in years:
        for path in (raw_root / f"{year}flat").rglob("*imagedata0.nc"):
            match = IMAGE_PATTERN.match(path.name)
            if not match:
                continue
            code = int(path.name[1:10])
            if code in index:
                raise ValueError(f"ambiguous archive mapping for manual code {code}: {index[code]} and {path}")
            index[code] = path
    return index


def prepare(raw_root: Path, manual_paths: list[Path], output: Path,
            coordinate_transform: str = "archive_corrected") -> None:
    import xarray as xr

    years = [int(re.search(r"(20\d{2})", path.stem).group(1)) for path in manual_paths]  # type: ignore[union-attr]
    image_index = index_images(raw_root, years)
    manual_raw: list[dict[str, Any]] = []
    manual_dates: set[str] = set()
    missing: list[dict[str, Any]] = []
    dimensions: dict[Path, tuple[int, int]] = {}
    for source_catalog, year in zip(manual_paths, years):
        for row_number, (code, x, y) in enumerate(manual_code(source_catalog), 1):
            path = image_index.get(code)
            if path is None:
                missing.append({"source_catalog": str(source_catalog), "row_number": row_number, "frame_code": code, "reason": "image_not_found"})
                continue
            match = IMAGE_PATTERN.match(path.name)
            assert match
            stamp = match.group("stamp")
            timestamp = datetime.strptime("20" + stamp, "%Y%m%d%H%M%S")
            if path not in dimensions:
                with xr.open_dataset(path, engine="netcdf4") as dataset:
                    image = dataset["IMAGEDATA0"].squeeze()
                    dimensions[path] = (int(image.shape[-2]), int(image.shape[-1]))
            height, width = dimensions[path]
            if coordinate_transform == "archive_corrected":
                centroid_x, centroid_y = width - y, width - x
                transform_description = "one_based_archive:(x,y)->(width-y,width-x)"
            elif coordinate_transform == "legacy":
                centroid_x, centroid_y = y, width - x
                transform_description = "legacy_rotate_plus90:(x,y)->(y,width-x)"
            else:
                raise ValueError(f"unsupported coordinate transform: {coordinate_transform}")
            manual_raw.append({
                "manual_detection_id": f"manual_{year}_{row_number:05d}",
                "frame_code": code,
                "filename": path.name,
                "source_filename": str(path.resolve()),
                "timestamp": timestamp.isoformat(),
                "observing_night_id": stamp[:6],
                "year": timestamp.year,
                "month": timestamp.month,
                "season": season(timestamp.month),
                "raw_x": x,
                "raw_y": y,
                "centroid_x": centroid_x,
                "centroid_y": centroid_y,
                "image_height": height,
                "image_width": width,
                "source_catalog": str(source_catalog.resolve()),
                "coordinate_transform": transform_description,
                "quality_control_status": "valid",
            })
            manual_dates.add(stamp[:6])
    image_rows = []
    for year in years:
        for path in sorted((raw_root / f"{year}flat").rglob("*imagedata0.nc")):
            match = IMAGE_PATTERN.match(path.name)
            if not match or match.group("stamp")[:6] not in manual_dates:
                continue
            stamp = match.group("stamp")
            timestamp = datetime.strptime("20" + stamp, "%Y%m%d%H%M%S")
            image_rows.append({
                "image_id": path.stem,
                "filename": path.name,
                "source_filename": str(path.resolve()),
                "timestamp": timestamp.isoformat(),
                "observing_night_id": stamp[:6],
                "year": timestamp.year,
                "month": timestamp.month,
                "season": season(timestamp.month),
                "manual_detection_count": sum(row["filename"] == path.name for row in manual_raw),
                "quality_control_status": "pending_inference",
            })
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "manual_detections.csv", manual_raw)
    write_csv(output / "image_manifest.csv", image_rows)
    nights = sorted({row["observing_night_id"] for row in image_rows})
    write_csv(output / "night_manifest.csv", [{"array_index": index, "observing_night_id": night,
                                               "image_count": sum(row["observing_night_id"] == night for row in image_rows),
                                               "manual_detection_count": sum(row["observing_night_id"] == night for row in manual_raw)}
                                              for index, night in enumerate(nights)])
    write_csv(output / "prepare_failures.csv", missing)
    write_json(output / "prepare_summary.json", {
        "status": "COMPLETED" if not missing else "COMPLETED_WITH_FAILURES",
        "manual_detections": len(manual_raw),
        "annotated_frames": len({row["filename"] for row in manual_raw}),
        "images": len(image_rows),
        "nights": len(nights),
        "missing_rows": len(missing),
        "coordinate_transform": coordinate_transform,
        **git_provenance(),
    })


def _load_model(checkpoint: Path, device: str, architecture: str = "secnn"):
    import torch
    from nets.RippleCNN import RippleCNN
    from nets.RippleSE import RippleSEModel

    model = RippleCNN(num_classes=2) if architecture == "vanilla" else RippleSEModel(num_classes=2)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("model_state", payload) if isinstance(payload, dict) else payload
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _normalize(image, method: str = "mad"):
    import numpy as np
    finite = np.isfinite(image)
    if not finite.any():
        raise ValueError("all pixels are invalid")
    if method == "mad":
        center = np.nanmedian(image)
        spread = np.nanmedian(np.abs(image - center))
    elif method == "standard":
        center = np.nanmean(image)
        spread = np.nanstd(image)
    else:
        raise ValueError(f"unsupported normalization method: {method}")
    if not np.isfinite(spread) or spread <= 0:
        raise ValueError(f"invalid frame {method} spread: {spread}")
    result = 0.5 * (image - center) / (spread * 4.0) + 0.5
    return np.clip(result, 0, 1)


def infer_score_grid(image, model, device: str, batch_size: int, patch_size: int = 41, stride: int = 5,
                     normalization: str = "mad"):
    import numpy as np
    import torch
    import torch.nn.functional as functional

    # Preserve legacy uint8 conversion before ToTensor.
    uint8 = (_normalize(image, normalization) * 255).astype(np.uint8)
    tensor = torch.from_numpy(uint8.copy()).to(device=device, dtype=torch.float32).div_(255.0)[None, None]
    columns = functional.unfold(tensor, kernel_size=patch_size, stride=stride).squeeze(0).transpose(0, 1)
    scores = []
    with torch.inference_mode():
        for start in range(0, columns.shape[0], batch_size):
            patches = columns[start:start + batch_size].reshape(-1, 1, patch_size, patch_size)
            scores.append(torch.softmax(model(patches), dim=1)[:, 1].cpu())
    values = torch.cat(scores).numpy()
    height, width = image.shape
    ny, nx = (height - patch_size) // stride + 1, (width - patch_size) // stride + 1
    return values.reshape(ny, nx)


def smooth_hamming(score_grid, height: int, width: int, patch_size: int = 41, stride: int = 5):
    import numpy as np
    from scipy.signal import windows

    ny, nx = score_grid.shape
    x = np.arange(nx) * stride + (patch_size + 1) / 2
    y = np.arange(ny) * stride + (patch_size + 1) / 2
    vertical = np.column_stack([np.interp(np.arange(1, height + 1), y, score_grid[:, index]) for index in range(nx)])
    full = np.vstack([np.interp(np.arange(1, width + 1), x, vertical[row]) for row in range(height)])
    size = int((patch_size - 1) / 4 + 1)
    kernel = windows.hamming(size)
    kernel /= kernel.sum()
    # Match the legacy interior-only Hamming replacement.
    horizontal = full.copy()
    for index in range(width - size + 1):
        horizontal[:, index + (size - 1) // 2] = full[:, index:index + size] @ kernel
    result = horizontal.copy()
    for index in range(height - size + 1):
        result[index + (size - 1) // 2] = kernel @ horizontal[index:index + size]
    return result


def extract_regions(full_score, threshold: float, minimum_area: int, maximum_eccentricity: float):
    import numpy as np
    from skimage.measure import label, regionprops

    labels = label(full_score > threshold)
    rows = []
    for region in regionprops(labels, intensity_image=full_score):
        if region.area < minimum_area or region.eccentricity > maximum_eccentricity:
            continue
        mask = labels == region.label
        weighted = full_score * mask
        total = weighted.sum()
        yy, xx = np.indices(weighted.shape)
        rows.append({
            "area": int(region.area),
            "eccentricity": float(region.eccentricity),
            "score_max": float(region.max_intensity),
            "score_mean": float(region.mean_intensity),
            "centroid_x": float((xx * weighted).sum() / total),
            "centroid_y": float((yy * weighted).sum() / total),
            "bbox_xmin": int(region.bbox[1]),
            "bbox_ymin": int(region.bbox[0]),
            "bbox_xmax": int(region.bbox[3]),
            "bbox_ymax": int(region.bbox[2]),
        })
    return rows


def infer_night(manifest: Path, night: str, checkpoint: Path, output: Path, batch_size: int,
                threshold: float, minimum_area: int, maximum_eccentricity: float, device: str,
                architecture: str = "secnn", normalization: str = "mad") -> None:
    import numpy as np
    import torch
    import xarray as xr
    from scipy.ndimage import rotate

    with manifest.open(newline="") as stream:
        images = [row for row in csv.DictReader(stream) if row["observing_night_id"] == night]
    if not images:
        raise ValueError(f"night {night} has no images in {manifest}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model = _load_model(checkpoint, device, architecture)
    checkpoint_hash = file_sha256(checkpoint)
    cache_key = hashlib.sha256(json.dumps({
        "checkpoint_sha256": checkpoint_hash, "normalization": normalization,
        "patch_size": 41, "stride": 5,
    }, sort_keys=True).encode()).hexdigest()[:16]
    cache_root = output / "score_cache" / cache_key / night
    detection_dir, qc_dir, status_dir = output / "detections", output / "qc", output / "night_status"
    for directory in (cache_root, detection_dir, qc_dir, status_dir):
        directory.mkdir(parents=True, exist_ok=True)
    detections, qc = [], []
    started = time.time()
    for image_index, row in enumerate(images):
        source = Path(row["source_filename"])
        cache_path = cache_root / f"{row['image_id']}.npz"
        image_started = time.time()
        try:
            with xr.open_dataset(source, engine="netcdf4") as dataset:
                image = np.squeeze(dataset["IMAGEDATA0"].values)
            image = rotate(image, 90, reshape=False)
            if cache_path.exists():
                with np.load(cache_path) as stored:
                    score_grid = stored["score_grid"]
                cache_status = "hit"
            else:
                score_grid = infer_score_grid(image, model, device, batch_size, normalization=normalization)
                with tempfile.NamedTemporaryFile(suffix=".npz", dir=cache_root, delete=False) as stream:
                    temporary = Path(stream.name)
                np.savez_compressed(temporary, score_grid=score_grid)
                temporary.replace(cache_path)
                cache_status = "miss"
            full_score = smooth_hamming(score_grid, *image.shape)
            regions = extract_regions(full_score, threshold, minimum_area, maximum_eccentricity)
            for region_index, region in enumerate(regions):
                detections.append({
                    "automated_detection_id": f"auto_{row['image_id']}_{region_index:03d}",
                    "filename": row["filename"],
                    "source_filename": row["source_filename"],
                    "timestamp": row["timestamp"],
                    "observing_night_id": night,
                    "year": row["year"],
                    "month": row["month"],
                    "season": row["season"],
                    **region,
                })
            qc.append({**row, "quality_control_status": "valid", "exclusion_reason": "",
                       "evaluated_windows": int(score_grid.size), "positive_regions": len(regions),
                       "cache_status": cache_status, "runtime_seconds": time.time() - image_started})
        except Exception as exc:
            qc.append({**row, "quality_control_status": "excluded", "exclusion_reason": f"{type(exc).__name__}: {exc}",
                       "evaluated_windows": 0, "positive_regions": 0, "cache_status": "error",
                       "runtime_seconds": time.time() - image_started})
    write_csv(detection_dir / f"{night}.csv", detections)
    write_csv(qc_dir / f"{night}.csv", qc)
    failures = sum(row["quality_control_status"] != "valid" for row in qc)
    write_json(status_dir / f"{night}.json", {
        "status": "COMPLETED" if failures == 0 else "COMPLETED_WITH_FAILURES",
        "night": night, "images": len(images), "detections": len(detections),
        "failed_images": failures, "runtime_seconds": time.time() - started,
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
        "cache_key": cache_key, "threshold": threshold, "minimum_area": minimum_area,
        "maximum_eccentricity": maximum_eccentricity, "device": device,
        "architecture": architecture, "normalization": normalization,
        **git_provenance(),
    })


def _read_many(paths: list[Path]) -> list[dict[str, str]]:
    rows = []
    for path in paths:
        with path.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    return rows


def infer_split(image_manifest: Path, split_manifest: Path, repeat: int, split: str,
                checkpoint: Path, output: Path, batch_size: int, threshold: float,
                minimum_area: int, maximum_eccentricity: float, device: str,
                architecture: str, normalization: str) -> None:
    with split_manifest.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if int(row["repeat_number"]) == repeat and row["split"] == split]
    nights = sorted({row["observing_night_id"] for row in rows})
    if not nights:
        raise ValueError(f"no nights for repeat={repeat}, split={split}")
    write_csv(output / "selected_nights.csv", [{"observing_night_id": night} for night in nights])
    for night in nights:
        infer_night(image_manifest, night, checkpoint, output, batch_size, threshold,
                    minimum_area, maximum_eccentricity, device, architecture, normalization)
    write_json(output / "split_inference_status.json", {
        "status": "COMPLETED", "repeat": repeat, "split": split, "nights": len(nights),
        "checkpoint": str(checkpoint.resolve()), "architecture": architecture,
        "normalization": normalization, **git_provenance(),
    })


def aggregate(prepared: Path, inference: Path, output: Path, cadence_minutes: float,
              spatial_link_pixels: float, match_pixels: float, night_list: Path | None = None) -> None:
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if night_list is not None:
        with night_list.open(newline="") as stream:
            expected_nights = [row["observing_night_id"] for row in csv.DictReader(stream)]
    else:
        with (prepared / "night_manifest.csv").open(newline="") as stream:
            expected_nights = [row["observing_night_id"] for row in csv.DictReader(stream)]
    missing = [night for night in expected_nights if not (inference / "night_status" / f"{night}.json").exists()]
    if missing:
        raise RuntimeError(f"cannot aggregate; missing {len(missing)} night shards: {missing}")
    manual = _read_many([prepared / "manual_detections.csv"])
    manual = [row for row in manual if row["observing_night_id"] in set(expected_nights)]
    automated = _read_many(sorted((inference / "detections").glob("*.csv")))
    qc = _read_many(sorted((inference / "qc").glob("*.csv")))
    by_manual, by_auto = defaultdict(list), defaultdict(list)
    for row in manual: by_manual[row["filename"]].append(row)
    for row in automated: by_auto[row["filename"]].append(row)
    pair_rows = []
    matched_manual, matched_auto = set(), set()
    for filename in sorted(set(by_manual) | set(by_auto)):
        left, right = by_manual[filename], by_auto[filename]
        if left and right:
            distances = np.array([[math.hypot(float(m["centroid_x"]) - float(a["centroid_x"]),
                                                    float(m["centroid_y"]) - float(a["centroid_y"])) for a in right] for m in left])
            rows, columns = linear_sum_assignment(distances)
            chosen = {(int(i), int(j)) for i, j in zip(rows, columns) if distances[i, j] <= match_pixels}
        else:
            distances = np.empty((len(left), len(right))); chosen = set()
        for i, manual_row in enumerate(left):
            for j, auto_row in enumerate(right):
                accepted = (i, j) in chosen
                if accepted:
                    matched_manual.add(manual_row["manual_detection_id"])
                    matched_auto.add(auto_row["automated_detection_id"])
                pair_rows.append({
                    "filename": filename,
                    "manual_detection_id": manual_row["manual_detection_id"],
                    "automated_detection_id": auto_row["automated_detection_id"],
                    "centroid_distance_pixels": float(distances[i, j]),
                    "matched": accepted,
                    "rejection_reason": "" if accepted else ("distance_exceeds_limit" if distances[i, j] > match_pixels else "one_to_one_assignment_conflict"),
                })
    manual_only = [row for row in manual if row["manual_detection_id"] not in matched_manual]
    automated_only = [row for row in automated if row["automated_detection_id"] not in matched_auto]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "frame_match_pairs.csv", pair_rows)
    write_csv(output / "manual_only_detections.csv", manual_only)
    write_csv(output / "automated_only_candidates.csv", automated_only)
    manual_link_input = [{**row, "detection_id": row["manual_detection_id"]} for row in manual]
    auto_link_input = [{**row, "detection_id": row["automated_detection_id"], "score": row["score_max"]} for row in automated]
    manual_linked = associate_temporally(manual_link_input, cadence_minutes=cadence_minutes, allowed_missing_frames=0,
                                         centroid_distance_pixels=spatial_link_pixels)
    auto_linked = associate_temporally(auto_link_input, cadence_minutes=cadence_minutes, allowed_missing_frames=0,
                                       centroid_distance_pixels=spatial_link_pixels)
    manual_events = event_catalog(manual_linked, cadence_minutes=cadence_minutes)
    auto_events = event_catalog(auto_linked, cadence_minutes=cadence_minutes)
    event_pairs = match_catalogs(manual_events, auto_events, maximum_temporal_gap_minutes=0,
                                 maximum_centroid_distance=match_pixels, minimum_iou=None,
                                 minimum_overlapping_frames=1, cadence_minutes=cadence_minutes,
                                 include_all_rejected=False)
    write_csv(output / "manual_events.csv", manual_events)
    write_csv(output / "automated_events.csv", auto_events)
    write_csv(output / "event_match_pairs.csv", event_pairs)
    metrics = event_metrics(event_pairs, len(manual_events), len(auto_events))
    valid_images = [row for row in qc if row["quality_control_status"] == "valid"]
    metrics.update({
        "manual_frame_detections": len(manual),
        "automated_frame_detections": len(automated),
        "matched_frame_detections": len(matched_manual),
        "manual_detection_recovery": len(matched_manual) / len(manual) if manual else None,
        "automated_detection_match_fraction": len(matched_auto) / len(automated) if automated else None,
        "automated_only_frame_candidates": len(automated_only),
        "manual_only_frame_detections": len(manual_only),
        "valid_images": len(valid_images),
        "excluded_images": len(qc) - len(valid_images),
        "usable_observing_hours": len(valid_images) * cadence_minutes / 60,
    })
    write_json(output / "metrics.json", metrics)
    write_json(output / "run_manifest.json", {
        "status": "COMPLETED",
        "stage": "manual_catalog_aggregation",
        "prepared_root": str(prepared.resolve()),
        "inference_root": str(inference.resolve()),
        "output_root": str(output.resolve()),
        "cadence_minutes": cadence_minutes,
        "spatial_link_pixels": spatial_link_pixels,
        "match_pixels": match_pixels,
        "allowed_missing_frames": 0,
        "minimum_overlapping_frames": 1,
        "event_assignment": "maximum_weight_one_to_one_sparse_components",
        "season_mapping": {name: list(months) for name, months in SEASONS.items()},
        "versions": package_versions(),
        **git_provenance(),
    })
    seasonal = []
    for name in SEASONS:
        valid = [row for row in valid_images if row["season"] == name]
        hours = len(valid) * cadence_minutes / 60
        manual_count = sum(row["season"] == name for row in manual)
        auto_count = sum(row["season"] == name for row in automated)
        auto_only_count = sum(row["season"] == name for row in automated_only)
        seasonal.append({"season": name, "valid_images": len(valid), "usable_observing_hours": hours,
                         "manual_detections": manual_count, "automated_detections": auto_count,
                         "automated_only_candidates": auto_only_count,
                         "manual_rate_per_100_hours": 100 * manual_count / hours if hours else None,
                         "automated_rate_per_100_hours": 100 * auto_count / hours if hours else None,
                         "automated_only_per_100_hours": 100 * auto_only_count / hours if hours else None})
    write_csv(output / "seasonal_exposure_rates.csv", seasonal)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    item = sub.add_parser("prepare")
    item.add_argument("--raw-root", type=Path, required=True)
    item.add_argument("--manual", type=Path, nargs="+", required=True)
    item.add_argument("--output", type=Path, required=True)
    item.add_argument("--coordinate-transform", choices=("archive_corrected", "legacy"),
                      default="archive_corrected")
    item = sub.add_parser("infer-night")
    item.add_argument("--manifest", type=Path, required=True)
    item.add_argument("--night", required=True)
    item.add_argument("--checkpoint", type=Path, required=True)
    item.add_argument("--output", type=Path, required=True)
    item.add_argument("--batch-size", type=int, default=2048)
    item.add_argument("--threshold", type=float, default=0.90)
    item.add_argument("--minimum-area", type=int, default=100)
    item.add_argument("--maximum-eccentricity", type=float, default=0.95)
    item.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    item.add_argument("--architecture", choices=("vanilla", "secnn"), default="secnn")
    item.add_argument("--normalization", choices=("standard", "mad"), default="mad")
    item = sub.add_parser("infer-split")
    item.add_argument("--image-manifest", type=Path, required=True)
    item.add_argument("--split-manifest", type=Path, required=True)
    item.add_argument("--repeat", type=int, required=True)
    item.add_argument("--split", choices=("train", "validation", "test"), required=True)
    item.add_argument("--checkpoint", type=Path, required=True)
    item.add_argument("--output", type=Path, required=True)
    item.add_argument("--batch-size", type=int, default=4096)
    item.add_argument("--threshold", type=float, default=0.90)
    item.add_argument("--minimum-area", type=int, default=100)
    item.add_argument("--maximum-eccentricity", type=float, default=0.95)
    item.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    item.add_argument("--architecture", choices=("vanilla", "secnn"), required=True)
    item.add_argument("--normalization", choices=("standard", "mad"), required=True)
    item = sub.add_parser("aggregate")
    item.add_argument("--prepared", type=Path, required=True)
    item.add_argument("--inference", type=Path, required=True)
    item.add_argument("--output", type=Path, required=True)
    item.add_argument("--cadence-minutes", type=float, default=2)
    item.add_argument("--spatial-link-pixels", type=float, default=8)
    item.add_argument("--match-pixels", type=float, default=20)
    item.add_argument("--night-list", type=Path)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "prepare":
        prepare(args.raw_root.resolve(), [path.resolve() for path in args.manual], args.output.resolve(),
                args.coordinate_transform)
    elif args.command == "infer-night":
        infer_night(args.manifest.resolve(), args.night, args.checkpoint.resolve(), args.output.resolve(),
                    args.batch_size, args.threshold, args.minimum_area, args.maximum_eccentricity, args.device,
                    args.architecture, args.normalization)
    elif args.command == "infer-split":
        infer_split(args.image_manifest.resolve(), args.split_manifest.resolve(), args.repeat, args.split,
                    args.checkpoint.resolve(), args.output.resolve(), args.batch_size, args.threshold,
                    args.minimum_area, args.maximum_eccentricity, args.device,
                    args.architecture, args.normalization)
    else:
        aggregate(args.prepared.resolve(), args.inference.resolve(), args.output.resolve(),
                  args.cadence_minutes, args.spatial_link_pixels, args.match_pixels,
                  args.night_list.resolve() if args.night_list else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
