"""Build source-linked patch data from manual points and same-frame backgrounds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .events import associate_temporally
from .utils import git_provenance, package_versions, write_csv, write_json


def _finite_stats(image, epsilon: float) -> dict[str, float]:
    import numpy as np

    finite = np.isfinite(image)
    if not finite.any():
        raise ValueError("source frame contains no finite pixels")
    values = image[finite].astype(np.float64)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    mean = float(np.mean(values))
    std = float(np.std(values))
    return {"frame_median": median, "frame_mad": max(mad, epsilon),
            "frame_mean": mean, "frame_std": max(std, epsilon),
            "normalization_epsilon": epsilon}


def _crop(image, x: float, y: float, patch_size: int):
    half = patch_size // 2
    xx, yy = int(round(x)), int(round(y))
    patch = image[yy - half:yy + half + 1, xx - half:xx + half + 1]
    if patch.shape != (patch_size, patch_size):
        raise ValueError(f"crop at ({x}, {y}) has shape {patch.shape}, expected {(patch_size, patch_size)}")
    return patch


def _background_point(
    *, seed: int, width: int, height: int, patch_size: int,
    forbidden: list[tuple[float, float]], reserved: list[tuple[float, float]],
    exclusion_pixels: float, radius_fraction: float,
) -> tuple[int, int]:
    rng = random.Random(seed)
    half = patch_size // 2
    cx, cy = width / 2, height / 2
    radius = min(width, height) * radius_fraction
    for _ in range(10000):
        x, y = rng.randint(half, width - half - 1), rng.randint(half, height - half - 1)
        if math.hypot(x - cx, y - cy) > radius:
            continue
        if any(math.hypot(x - px, y - py) < exclusion_pixels for px, py in forbidden):
            continue
        if any(math.hypot(x - px, y - py) < patch_size for px, py in reserved):
            continue
        return x, y
    raise RuntimeError("unable to sample a spatially separated background patch")


def build_manifest(
    manual_manifest: Path,
    output_manifest: Path,
    patch_root: Path,
    *,
    seed: int = 731,
    patch_size: int = 41,
    exclusion_pixels: float = 60.0,
    radius_fraction: float = 0.45,
    epsilon: float = 1e-6,
) -> None:
    """Create one positive and one deterministic background patch per annotation.

    Full frames are rotated +90 degrees with the audited legacy operation.
    Background labels are explicitly marked as unadjudicated candidates.
    """
    import numpy as np
    import xarray as xr
    from scipy.ndimage import rotate

    with manual_manifest.open(newline="") as stream:
        manual = list(csv.DictReader(stream))
    if not manual:
        raise ValueError(f"manual manifest is empty: {manual_manifest}")

    link_input = [{**row, "detection_id": row["manual_detection_id"]} for row in manual]
    linked = associate_temporally(link_input, cadence_minutes=2, allowed_missing_frames=0,
                                  centroid_distance_pixels=8)
    event_by_detection = {row["manual_detection_id"]: row["event_id"] for row in linked}
    by_frame: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manual:
        by_frame[row["source_filename"]].append(row)

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    patch_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for source_name in sorted(by_frame):
        source_rows = sorted(by_frame[source_name], key=lambda row: row["manual_detection_id"])
        try:
            with xr.open_dataset(source_name, engine="netcdf4") as dataset:
                image = np.squeeze(dataset["IMAGEDATA0"].values)
            image = rotate(image, 90, reshape=False)
            height, width = image.shape
            stats = _finite_stats(image, epsilon)
            positives = [(float(row["centroid_x"]), float(row["centroid_y"])) for row in source_rows]
            reserved: list[tuple[float, float]] = []
            for row in source_rows:
                detection_id = row["manual_detection_id"]
                digest_seed = int(hashlib.sha256(f"{seed}|{detection_id}".encode()).hexdigest()[:16], 16)
                bx, by = _background_point(seed=digest_seed, width=width, height=height,
                                           patch_size=patch_size, forbidden=positives, reserved=reserved,
                                           exclusion_pixels=exclusion_pixels, radius_fraction=radius_fraction)
                reserved.append((bx, by))
                samples = [
                    ("ripple", detection_id, float(row["centroid_x"]), float(row["centroid_y"]),
                     event_by_detection[detection_id], "manual_point"),
                    ("none", f"background_{detection_id}", float(bx), float(by),
                     f"background_event_{detection_id}", "spatially_separated_unadjudicated_background"),
                ]
                for label, identifier, x, y, event_id, label_source in samples:
                    patch = _crop(image, x, y, patch_size).astype(np.float32)
                    patch_hash = hashlib.sha256(patch.tobytes()).hexdigest()
                    patch_path = patch_root / label / f"{identifier}.npy"
                    patch_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(patch_path, patch)
                    records.append({
                        "image_or_patch_id": identifier,
                        "patch_path": str(patch_path.resolve()),
                        "source_filename": str(Path(source_name).resolve()),
                        "timestamp": row["timestamp"],
                        "observing_night_id": row["observing_night_id"],
                        "event_id": event_id,
                        "year": row["year"], "month": row["month"], "season": row["season"],
                        "class_label": label, "class_index": 1 if label == "ripple" else 0,
                        "label_source": label_source,
                        "centroid_x": x, "centroid_y": y,
                        "patch_hash": patch_hash,
                        "source_catalog": row["source_catalog"],
                        "quality_control_status": "valid",
                        "input_representation": "archive_IMAGEDATA0_provenance_unverified_likely_difference",
                        "rotation": "scipy_rotate_plus90_reshape_false",
                        "patch_size": patch_size,
                        **stats,
                    })
        except Exception as exc:
            failures.append({"source_filename": source_name, "rows": len(source_rows),
                             "reason": f"{type(exc).__name__}: {exc}"})
    fields = list(records[0]) if records else []
    write_csv(output_manifest, records, fields)
    write_csv(output_manifest.with_name(output_manifest.stem + "_failures.csv"), failures)
    write_json(output_manifest.with_suffix(".summary.json"), {
        "status": "COMPLETED" if not failures else "COMPLETED_WITH_FAILURES",
        "rows": len(records),
        "class_counts": {"ripple": sum(r["class_label"] == "ripple" for r in records),
                         "none": sum(r["class_label"] == "none" for r in records)},
        "source_frames": len(by_frame),
        "nights": len({r["observing_night_id"] for r in records}),
        "failures": len(failures),
        "seed": seed, "patch_size": patch_size, "exclusion_pixels": exclusion_pixels,
        "negative_radius_fraction": radius_fraction,
        "negative_label_limitation": "spatially separated background candidates are not independently adjudicated",
        "versions": package_versions(), **git_provenance(),
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual-manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--patch-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--patch-size", type=int, default=41)
    parser.add_argument("--exclusion-pixels", type=float, default=60)
    parser.add_argument("--negative-radius-fraction", type=float, default=0.45)
    args = parser.parse_args()
    build_manifest(args.manual_manifest.resolve(), args.output_manifest.resolve(), args.patch_root.resolve(),
                   seed=args.seed, patch_size=args.patch_size, exclusion_pixels=args.exclusion_pixels,
                   radius_fraction=args.negative_radius_fraction)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
