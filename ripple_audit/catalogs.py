"""Catalog loading and score-cache extraction with explicit failure tables."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import re
from typing import Any

from .coordinates import in_bounds, legacy_manual_to_inference
from .utils import read_csv, stable_id, write_csv

IMAGE_PATTERN = re.compile(r"(?P<stamp>\d{12})\d*oh_imagedata0\.nc$")


def timestamp_from_filename(name: str) -> datetime:
    match = IMAGE_PATTERN.search(Path(name).name)
    if not match:
        raise ValueError(f"filename has no 12-digit timestamp: {name}")
    return datetime.strptime("20" + match.group("stamp"), "%Y%m%d%H%M%S")


def season(month: int) -> str:
    if month in (3, 4, 5): return "spring"
    if month in (6, 7, 8): return "summer"
    if month in (9, 10, 11): return "autumn"
    return "winter"


def index_raw_images(raw_root: Path, years: tuple[int, ...] = (2003, 2004)) -> dict[int, Path]:
    index: dict[int, Path] = {}
    duplicates: dict[int, list[Path]] = defaultdict(list)
    for year in years:
        for path in (raw_root / f"{year}flat").rglob("*imagedata0.nc"):
            match = IMAGE_PATTERN.search(path.name)
            if not match: continue
            code = int(path.name[1:10]); duplicates[code].append(path)
    ambiguous = {code: paths for code, paths in duplicates.items() if len(paths) != 1}
    if ambiguous:
        sample = next(iter(ambiguous.items()))
        raise ValueError(f"ambiguous raw-image codes ({len(ambiguous)}); example {sample}")
    return {code: paths[0] for code, paths in duplicates.items()}


def load_manual_points(paths: list[Path], raw_root: Path, failures_path: Path) -> list[dict[str, Any]]:
    import numpy as np
    import xarray as xr

    index = index_raw_images(raw_root)
    records: list[dict[str, Any]] = []; failures: list[dict[str, Any]] = []
    dimensions: dict[Path, tuple[int, int]] = {}
    for path in paths:
        year_match = re.search(r"20\d{2}", path.stem)
        year = int(year_match.group()) if year_match else 2000
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            fields = line.split()
            if not fields: continue
            try:
                if len(fields) != 3: raise ValueError("expected frame_code x y")
                code, source_x, source_y = int(float(fields[0])), float(fields[1]), float(fields[2])
                image_path = index.get(code)
                if image_path is None: raise FileNotFoundError("raw image not found")
                if image_path not in dimensions:
                    with xr.open_dataset(image_path) as dataset:
                        array = np.squeeze(dataset["IMAGEDATA0"].values)
                    if array.ndim != 2: raise ValueError(f"IMAGEDATA0 is {array.ndim}D")
                    dimensions[image_path] = array.shape
                height, width = dimensions[image_path]
                x, y = legacy_manual_to_inference(source_x, source_y, width=width, height=height)
                timestamp = timestamp_from_filename(image_path.name)
                valid = in_bounds(x, y, width=width, height=height)
                status = "valid" if valid else "invalid_coordinate"
                records.append({
                    "manual_detection_id": stable_id("manual", path.name, line_number, code, source_x, source_y),
                    "manual_annotation_id": stable_id("manual", path.name, line_number, code, source_x, source_y),
                    "frame_id": image_path.stem, "filename": image_path.name,
                    "source_filename": str(image_path.resolve()), "timestamp": timestamp.isoformat(),
                    "night_id": timestamp.strftime("%y%m%d"), "observing_night": timestamp.strftime("%y%m%d"), "season": season(timestamp.month),
                    "source_x": source_x, "source_y": source_y, "centroid_x": x, "centroid_y": y,
                    "image_width": width, "image_height": height,
                    "transformation_applied": "one_based_archive:(x,y)->(width-y,width-x)",
                    "in_bounds": valid, "source_catalog": str(path.resolve()),
                    "source_row": line_number, "quality_status": status,
                })
            except Exception as exc:
                failures.append({"source_catalog": str(path), "source_row": line_number,
                                 "raw_line": line, "reason": f"{type(exc).__name__}: {exc}"})
    write_csv(failures_path, failures, ["source_catalog", "source_row", "raw_line", "reason"])
    return records


def image_manifest_for_manual_nights(manual: list[dict[str, Any]], raw_root: Path) -> list[dict[str, Any]]:
    nights = {row["night_id"] for row in manual}
    rows: list[dict[str, Any]] = []
    for year in sorted({2000 + int(night[:2]) for night in nights}):
        for path in (raw_root / f"{year}flat").rglob("*imagedata0.nc"):
            try: timestamp = timestamp_from_filename(path.name)
            except ValueError: continue
            night = timestamp.strftime("%y%m%d")
            if night not in nights: continue
            rows.append({"frame_id": path.stem, "filename": path.name, "source_filename": str(path.resolve()),
                         "timestamp": timestamp.isoformat(), "night_id": night, "season": season(timestamp.month)})
    return sorted(rows, key=lambda row: (row["timestamp"], row["filename"]))


def _rle(mask) -> list[list[int]]:
    import numpy as np
    flat = np.asarray(mask, dtype=np.uint8).ravel()
    indices = np.flatnonzero(flat)
    if not len(indices): return []
    runs: list[list[int]] = []; start = previous = int(indices[0])
    for value in map(int, indices[1:]):
        if value != previous + 1:
            runs.append([start, previous - start + 1]); start = value
        previous = value
    runs.append([start, previous - start + 1])
    return runs


def smooth_hamming_fast(score_grid, height: int, width: int, patch_size: int = 41, stride: int = 5):
    """Vectorized equivalent of the repository's legacy interpolation/smoothing."""
    import numpy as np
    from scipy.interpolate import interp1d
    from scipy.signal import windows
    from numpy.lib.stride_tricks import sliding_window_view

    grid = np.asarray(score_grid, float)
    ny, nx = grid.shape
    x = np.arange(nx) * stride + (patch_size + 1) / 2
    y = np.arange(ny) * stride + (patch_size + 1) / 2
    target_y = np.arange(1, height + 1); target_x = np.arange(1, width + 1)
    vertical = interp1d(y, grid, axis=0, bounds_error=False, fill_value=(grid[0], grid[-1]))(target_y)
    full = interp1d(x, vertical, axis=1, bounds_error=False, fill_value=(vertical[:, 0], vertical[:, -1]))(target_x)
    size = int((patch_size - 1) / 4 + 1); kernel = windows.hamming(size); kernel /= kernel.sum(); offset = (size - 1) // 2
    horizontal = full.copy(); horizontal[:, offset:width-offset] = sliding_window_view(full, size, axis=1) @ kernel
    result = horizontal.copy(); result[offset:height-offset] = np.tensordot(sliding_window_view(horizontal, size, axis=0), kernel, axes=([2], [0]))
    return result


def extract_frame_detections(image_manifest: list[dict[str, Any]], score_root: Path, output: Path,
                             *, threshold: float, minimum_area: int, maximum_eccentricity: float,
                             patch_size: int, stride: int, image_height: int | None = None,
                             image_width: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np
    from skimage.measure import label, regionprops

    detections: list[dict[str, Any]] = []; failures: list[dict[str, Any]] = []
    cache_index = {path.stem: path for path in score_root.rglob("*.npz")}
    def process(frame):
        try:
            cache = cache_index.get(frame["frame_id"])
            if cache is None: raise FileNotFoundError("cached score grid not found")
            with np.load(cache) as stored: grid = np.asarray(stored["score_grid"], float)
            if image_height is None or image_width is None:
                import xarray as xr
                with xr.open_dataset(frame["source_filename"]) as dataset:
                    raw = np.squeeze(dataset["IMAGEDATA0"].values)
                height, width = raw.shape
            else:
                height, width = image_height, image_width
            score = smooth_hamming_fast(grid, height, width, patch_size, stride)
            labels = label(score > threshold)
            positive_windows = int(np.count_nonzero(grid > threshold))
            frame_detections = []
            for index, region in enumerate(regionprops(labels, intensity_image=score)):
                if region.area < minimum_area or region.eccentricity > maximum_eccentricity: continue
                mask = labels == region.label; weighted = score * mask; total = float(weighted.sum())
                yy, xx = np.indices(mask.shape); cx = float((xx * weighted).sum() / total); cy = float((yy * weighted).sum() / total)
                identifier = stable_id("auto_detection", frame["frame_id"], index, threshold, region.label)
                minr, minc, maxr, maxc = region.bbox
                frame_detections.append({
                    "frame_detection_id": identifier,
                    "frame_id": frame["frame_id"], "filename": frame["filename"],
                    "source_filename": frame["source_filename"], "timestamp": frame["timestamp"],
                    "night_id": frame["night_id"], "observing_night": frame["night_id"], "season": frame["season"],
                    "automated_cluster_id": identifier, "centroid_x": cx, "centroid_y": cy,
                    "bbox_xmin": minc, "bbox_ymin": minr, "bbox_xmax": maxc, "bbox_ymax": maxr,
                    "bounding_box": json.dumps([minc, minr, maxc, maxr]), "footprint_path": "",
                    "footprint_or_mask_path": "embedded:mask_rle",
                    "mask_rle": json.dumps({"shape": [height, width], "runs": _rle(mask)}),
                    "area_pixels": int(region.area), "max_score": float(region.max_intensity),
                    "maximum_model_score": float(region.max_intensity),
                    "mean_score": float(region.mean_intensity), "mean_model_score": float(region.mean_intensity),
                    "number_positive_windows": positive_windows,
                    "number_of_positive_windows": positive_windows,
                    "field_of_view_status": "no_mask_available", "valid_field_of_view": "unknown_no_mask_available",
                    "score_cache_path": str(cache.resolve()),
                    "image_width": width, "image_height": height,
                })
            return frame_detections, None
        except Exception as exc:
            return [], {**frame, "reason": f"{type(exc).__name__}: {exc}"}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as executor:
        for frame_detections, failure in executor.map(process, image_manifest):
            detections.extend(frame_detections)
            if failure: failures.append(failure)
    write_csv(output / "diagnostics" / "frame_extraction_failures.csv", failures)
    return detections, failures
