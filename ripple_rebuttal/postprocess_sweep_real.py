"""Validation-only threshold and temporal event-building sweep from score caches."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .events import associate_temporally, event_catalog, event_metrics, match_catalogs
from .manual_validation import extract_regions, smooth_hamming
from .utils import write_csv, write_json


def sweep(run_root: Path, prepared: Path, output: Path, *, height: int, width: int,
          minimum_area: int = 100, maximum_eccentricity: float = 0.95) -> None:
    import numpy as np

    thresholds = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99)
    distances, missing_frames = (4.0, 8.0, 12.0), (0, 1, 2, 3)
    with (run_root / "inference/selected_nights.csv").open(newline="") as stream:
        nights = {row["observing_night_id"] for row in csv.DictReader(stream)}
    with (prepared / "image_manifest.csv").open(newline="") as stream:
        images = [row for row in csv.DictReader(stream) if row["observing_night_id"] in nights]
    with (prepared / "manual_detections.csv").open(newline="") as stream:
        manual = [row for row in csv.DictReader(stream) if row["observing_night_id"] in nights]
    cache_roots = [path for path in (run_root / "inference/score_cache").iterdir() if path.is_dir()]
    if len(cache_roots) != 1:
        raise RuntimeError(f"expected one score-cache key under {run_root}, found {cache_roots}")
    manual_link_input = [
        {**row, "detection_id": row["manual_detection_id"]} for row in manual
    ]
    output.mkdir(parents=True, exist_ok=True)
    detections_by_threshold: dict[float, list[dict]] = {value: [] for value in thresholds}
    for image_row in images:
        cache_path = cache_roots[0] / image_row["observing_night_id"] / f"{image_row['image_id']}.npz"
        if not cache_path.exists():
            raise FileNotFoundError(f"missing cached score grid: {cache_path}")
        with np.load(cache_path) as stored:
            full_score = smooth_hamming(stored["score_grid"], height, width)
        for threshold in thresholds:
            for index, region in enumerate(extract_regions(full_score, threshold, minimum_area, maximum_eccentricity)):
                detections_by_threshold[threshold].append({
                    "detection_id": f"{image_row['image_id']}_{threshold:.2f}_{index:03d}",
                    "timestamp": image_row["timestamp"], "observing_night_id": image_row["observing_night_id"],
                    "season": image_row["season"], "score": region["score_max"], **region,
                })
    for threshold, detections in detections_by_threshold.items():
        write_csv(output / f"detections_threshold_{threshold:.2f}.csv", detections)
    hours = len(images) * 2 / 60
    rows = []
    for threshold in thresholds:
        detections = detections_by_threshold[threshold]
        for distance in distances:
            for missing in missing_frames:
                manual_linked = associate_temporally(
                    manual_link_input, cadence_minutes=2,
                    allowed_missing_frames=missing,
                    centroid_distance_pixels=distance)
                manual_events = event_catalog(manual_linked, cadence_minutes=2)
                linked = associate_temporally(detections, cadence_minutes=2, allowed_missing_frames=missing,
                                               centroid_distance_pixels=distance)
                automated_events = event_catalog(linked, cadence_minutes=2)
                pairs = match_catalogs(manual_events, automated_events, maximum_temporal_gap_minutes=0,
                                       maximum_centroid_distance=20, minimum_iou=None,
                                       minimum_overlapping_frames=1, cadence_minutes=2,
                                       include_all_rejected=False)
                metrics = event_metrics(pairs, len(manual_events), len(automated_events))
                durations = np.asarray([float(event["duration_minutes"]) for event in automated_events])
                candidate_pairs = [row for row in pairs if row["candidate"]]
                manual_candidates: dict[str, set[str]] = {}
                auto_candidates: dict[str, set[str]] = {}
                for pair in candidate_pairs:
                    manual_candidates.setdefault(pair["manual_event_id"], set()).add(pair["automated_event_id"])
                    auto_candidates.setdefault(pair["automated_event_id"], set()).add(pair["manual_event_id"])
                rows.append({
                    "source_split": "validation", "score_threshold": threshold,
                    "spatial_link_distance_pixels": distance, "allowed_missing_frames": missing,
                    "manual_events": metrics["manual_events"], "automated_events": metrics["automated_events"],
                    "matched_events": metrics["matched_events"], "manual_only_events": metrics["manual_only_events"],
                    "automated_only_candidates": metrics["automated_only_candidates"],
                    "manual_catalog_recovery": metrics["manual_catalog_recovery"],
                    "automated_match_fraction": metrics["automated_match_fraction"],
                    "usable_observing_hours": hours,
                    "automated_only_per_100_hours": 100 * metrics["automated_only_candidates"] / hours if hours else None,
                    "median_event_duration_minutes": float(np.median(durations)) if len(durations) else None,
                    "p95_event_duration_minutes": float(np.percentile(durations, 95)) if len(durations) else None,
                    "events_over_30_minutes": int((durations > 30).sum()),
                    "events_over_45_minutes": int((durations > 45).sum()),
                    "events_over_60_minutes": int((durations > 60).sum()),
                    "events_over_120_minutes": int((durations > 120).sum()),
                    "fragmentation_rate": sum(len(value) > 1 for value in manual_candidates.values()) / len(manual_events) if manual_events else None,
                    "merge_rate": sum(len(value) > 1 for value in auto_candidates.values()) / len(automated_events) if automated_events else None,
                })
    write_csv(output / "sweep.csv", rows)
    eligible = [row for row in rows if float(row["manual_catalog_recovery"] or 0) >= 0.90]
    selected = min(eligible, key=lambda row: (float(row["automated_only_per_100_hours"]),
                                               -float(row["manual_catalog_recovery"]))) if eligible else None
    write_json(output / "selection.json", {
        "status": "SELECTED" if selected else "NO_SETTING_MET_RECOVERY_CONSTRAINT",
        "selection_split": "validation", "minimum_manual_catalog_recovery": 0.90,
        "criterion": "lowest automated-only candidates per 100 hours among recovery >= 0.90",
        "selected": selected, "combination_count": len(rows),
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--minimum-area", type=int, default=100)
    parser.add_argument("--maximum-eccentricity", type=float, default=0.95)
    args = parser.parse_args(); sweep(args.run_root.resolve(), args.prepared.resolve(), args.output.resolve(),
                                      height=args.height, width=args.width, minimum_area=args.minimum_area,
                                      maximum_eccentricity=args.maximum_eccentricity); return 0


if __name__ == "__main__":
    raise SystemExit(main())
