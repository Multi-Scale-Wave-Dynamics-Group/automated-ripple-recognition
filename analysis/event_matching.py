#!/usr/bin/env python3
"""Standardize, link, and match manual and automated ripple detections.

The defaults are deliberately explicit and provisional. The repository's
legacy frame matcher uses same-frame Hungarian assignment and a 20-pixel
centroid limit. The event linker below adds a documented nearest-track rule
using the configured cadence, maximum frame gap, and merge distance.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from revision_utils import DEFAULT_CONFIG, load_config, resolve_path

TIME_COLUMNS = ("timestamp", "datetime", "start_time", "time")


def _manual_dat(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, sep=r"\s+", header=None, names=["frame_code", "x", "y"], dtype={"frame_code": str})
    year_match = re.search(r"(20\d{2})", path.stem)
    year_prefix = year_match.group(1)[:2] if year_match else "20"
    code = data["frame_code"].str.zfill(9)
    data["timestamp"] = pd.to_datetime(year_prefix + code, format="%Y%m%d%H%M", errors="coerce")
    data["filename"] = code.str.zfill(10).str.slice(1) + "00oh_imagedata0.nc"
    data["source"] = "manual"
    return data


def load_catalog(path: str | Path | list[str | Path]) -> pd.DataFrame:
    """Load CSV, pickle, parquet, JSON, or raw manual ``.dat`` catalogs."""
    if isinstance(path, list):
        return pd.concat([load_catalog(item) for item in path], ignore_index=True)
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".dat":
        return _manual_dat(source)
    if suffix == ".csv":
        return pd.read_csv(source, low_memory=False)
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(source)
    if suffix == ".parquet":
        return pd.read_parquet(source)
    if suffix in {".json", ".jsonl"}:
        return pd.read_json(source, lines=suffix == ".jsonl")
    raise ValueError(f"unsupported catalog format: {source}")


def standardize_catalog(frame: pd.DataFrame, source: str | None = None) -> pd.DataFrame:
    """Return a catalog with canonical timestamps, centroids, scores, and IDs."""
    df = frame.copy()
    aliases = {
        "centroid_x": ("centroid_x", "weighted_centroid_x", "weighted_centroid_x_full", "centroid_x_full", "ml_x", "x"),
        "centroid_y": ("centroid_y", "weighted_centroid_y", "weighted_centroid_y_full", "centroid_y_full", "ml_y", "y"),
        "score": ("score", "probability", "max_intensity", "mean_intensity"),
    }
    for canonical, candidates in aliases.items():
        if canonical not in df:
            existing = next((name for name in candidates if name in df), None)
            df[canonical] = df[existing] if existing else np.nan
    timestamp_name = next((name for name in TIME_COLUMNS if name in df), None)
    if timestamp_name:
        df["timestamp"] = pd.to_datetime(df[timestamp_name], errors="coerce")
    elif "filename" in df:
        code = df["filename"].astype(str).str.extract(r"(\d{12})", expand=False)
        df["timestamp"] = pd.to_datetime("20" + code, format="%Y%m%d%H%M%S", errors="coerce")
    else:
        df["timestamp"] = pd.NaT
    if "start_time" in df:
        df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
    else:
        df["start_time"] = df["timestamp"]
    if "end_time" in df:
        df["end_time"] = pd.to_datetime(df["end_time"], errors="coerce")
    else:
        df["end_time"] = df["timestamp"]
    if source is not None:
        df["source"] = source
    elif "source" not in df:
        df["source"] = "unknown"
    df["source"] = df["source"].replace({"human": "manual", "ml": "model", "automated": "model"})
    if "detection_id" not in df:
        df["detection_id"] = [f"{str(s)}_d{i:06d}" for i, s in enumerate(df["source"])]
    return df


def _spatial_distance(row_a: pd.Series, row_b: pd.Series) -> float:
    if all(pd.notna([row_a.get("centroid_x"), row_a.get("centroid_y"), row_b.get("centroid_x"), row_b.get("centroid_y")])):
        return float(np.hypot(row_a["centroid_x"] - row_b["centroid_x"], row_a["centroid_y"] - row_b["centroid_y"]))
    if all(pd.notna([row_a.get("lat"), row_a.get("lon"), row_b.get("lat"), row_b.get("lon")])):
        lat1, lat2 = np.radians([row_a["lat"], row_b["lat"]])
        dlat = lat2 - lat1
        dlon = np.radians(row_b["lon"] - row_a["lon"])
        hav = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        return float(6371.0 * 2 * np.arcsin(np.sqrt(hav)))
    return np.nan


def cluster_detections_if_needed(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Link frame detections into events with a chronological nearest-track rule.

    A track may accept at most one detection per timestamp. A detection joins
    the nearest active track when the time gap is no larger than
    ``max_frame_gap * cadence_minutes`` and centroid distance is no larger than
    ``merge_distance_pixels``. Otherwise a new event starts.
    """
    df = standardize_catalog(frame).sort_values(["timestamp", "detection_id"]).reset_index(drop=True)
    if "event_id" in df and df["event_id"].notna().all():
        return df
    options = config["event_matching"]
    max_minutes = float(options["max_frame_gap"]) * float(options["cadence_minutes"])
    max_distance = float(options["merge_distance_pixels"])
    assigned = pd.Series(index=df.index, dtype="object")
    next_id = 0
    for source, indices in df.groupby("source", sort=False).groups.items():
        active: dict[str, tuple[pd.Timestamp, pd.Series]] = {}
        for timestamp, time_indices in df.loc[indices].groupby("timestamp", sort=True).groups.items():
            used_tracks: set[str] = set()
            for index in time_indices:
                row = df.loc[index]
                candidates: list[tuple[float, str]] = []
                for event_id, (last_time, last_row) in active.items():
                    gap = (timestamp - last_time).total_seconds() / 60.0
                    if event_id in used_tracks or gap < 0 or gap > max_minutes:
                        continue
                    distance = _spatial_distance(row, last_row)
                    if np.isfinite(distance) and distance <= max_distance:
                        candidates.append((distance, event_id))
                if candidates:
                    event_id = min(candidates)[1]
                else:
                    event_id = f"{source}_e{next_id:06d}"
                    next_id += 1
                assigned.loc[index] = event_id
                active[event_id] = (timestamp, row)
                used_tracks.add(event_id)
    df["event_id"] = assigned
    return df


def summarize_events(detections: pd.DataFrame, cadence_minutes: float = 2.0) -> pd.DataFrame:
    df = detections.copy()
    records: list[dict[str, Any]] = []
    for event_id, group in df.groupby("event_id", sort=False):
        group = group.sort_values("timestamp")
        record: dict[str, Any] = {
            "event_id": event_id,
            "source": group["source"].iloc[0],
            "start_time": group["timestamp"].min(),
            "end_time": group["timestamp"].max(),
            "centroid_x": group["centroid_x"].mean(),
            "centroid_y": group["centroid_y"].mean(),
            "score": group["score"].max(),
            "n_detections": len(group),
            "first_x": group["centroid_x"].iloc[0],
            "first_y": group["centroid_y"].iloc[0],
            "last_x": group["centroid_x"].iloc[-1],
            "last_y": group["centroid_y"].iloc[-1],
            "filename": group["filename"].iloc[0] if "filename" in group else np.nan,
        }
        record["lifetime_minutes"] = (record["end_time"] - record["start_time"]).total_seconds() / 60.0 + cadence_minutes
        for name in ("lat", "lon", "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"):
            if name in group:
                if name.endswith("min"):
                    record[name] = group[name].min()
                elif name.endswith("max"):
                    record[name] = group[name].max()
                else:
                    record[name] = group[name].mean()
        records.append(record)
    return pd.DataFrame(records)


def _temporal_gap_minutes(a: pd.Series, b: pd.Series) -> float:
    if a["end_time"] < b["start_time"]:
        return float((b["start_time"] - a["end_time"]).total_seconds() / 60)
    if b["end_time"] < a["start_time"]:
        return float((a["start_time"] - b["end_time"]).total_seconds() / 60)
    return 0.0


def _bbox_iou(a: pd.Series, b: pd.Series) -> float:
    names = ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")
    if not all(name in a.index and name in b.index and pd.notna(a[name]) and pd.notna(b[name]) for name in names):
        return np.nan
    ix1, iy1 = max(a.bbox_xmin, b.bbox_xmin), max(a.bbox_ymin, b.bbox_ymin)
    ix2, iy2 = min(a.bbox_xmax, b.bbox_xmax), min(a.bbox_ymax, b.bbox_ymax)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a.bbox_xmax - a.bbox_xmin) * max(0.0, a.bbox_ymax - a.bbox_ymin)
    area_b = max(0.0, b.bbox_xmax - b.bbox_xmin) * max(0.0, b.bbox_ymax - b.bbox_ymin)
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else np.nan


def match_events(manual_events: pd.DataFrame, model_events: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """One-to-one event assignment using configured temporal and spatial rules."""
    options = config["event_matching"]
    temporal = options.get("temporal_tolerance_minutes")
    temporal = 0.0 if temporal is None else float(temporal)
    pixel_limit = options.get("spatial_tolerance_pixels")
    if pixel_limit is None:
        pixel_limit = options.get("inferred_existing_same_frame_distance_pixels")
    km_limit = options.get("spatial_tolerance_km")
    iou_limit = options.get("iou_threshold")
    cost = np.full((len(manual_events), len(model_events)), np.inf)
    details: dict[tuple[int, int], tuple[float, float, float]] = {}
    for i, (_, manual) in enumerate(manual_events.iterrows()):
        for j, (_, model) in enumerate(model_events.iterrows()):
            time_gap = _temporal_gap_minutes(manual, model)
            if time_gap > temporal:
                continue
            distance = _spatial_distance(manual, model)
            iou = _bbox_iou(manual, model)
            spatial_ok = True
            if pixel_limit is not None and np.isfinite(distance):
                spatial_ok &= distance <= float(pixel_limit)
            if km_limit is not None and all(name in manual.index and name in model.index for name in ("lat", "lon")):
                spatial_ok &= distance <= float(km_limit)
            if iou_limit is not None:
                spatial_ok &= np.isfinite(iou) and iou >= float(iou_limit)
            if not spatial_ok:
                continue
            cost[i, j] = (0.0 if not np.isfinite(distance) else distance) + time_gap * 1_000.0
            details[(i, j)] = (time_gap, distance, iou)
    rows: list[dict[str, Any]] = []
    if cost.size and np.isfinite(cost).any():
        finite_cost = np.where(np.isfinite(cost), cost, 1e12)
        manual_indices, model_indices = linear_sum_assignment(finite_cost)
        for i, j in zip(manual_indices, model_indices, strict=True):
            if not np.isfinite(cost[i, j]):
                continue
            time_gap, distance, iou = details[(i, j)]
            rows.append({
                "manual_event_id": manual_events.iloc[i]["event_id"],
                "model_event_id": model_events.iloc[j]["event_id"],
                "temporal_gap_minutes": time_gap,
                "centroid_distance": distance,
                "bbox_iou": iou,
            })
    return pd.DataFrame(rows, columns=["manual_event_id", "model_event_id", "temporal_gap_minutes", "centroid_distance", "bbox_iou"])


def compute_event_metrics(matches: pd.DataFrame, manual_events: pd.DataFrame, model_events: pd.DataFrame) -> dict[str, float | int]:
    n_manual, n_model, n_match = len(manual_events), len(model_events), len(matches)
    return {
        "manual_events": n_manual,
        "automated_events": n_model,
        "matched_manual_events": matches["manual_event_id"].nunique() if len(matches) else 0,
        "matched_automated_events": matches["model_event_id"].nunique() if len(matches) else 0,
        "model_only_events": n_model - n_match,
        "manual_only_events": n_manual - n_match,
        "event_recovery_rate": n_match / n_manual if n_manual else np.nan,
        "automated_agreement": n_match / n_model if n_model else np.nan,
        "relative_count_bias": (n_model - n_manual) / n_manual if n_manual else np.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--manual")
    parser.add_argument("--automated")
    parser.add_argument("--output", default="revision_outputs/metrics/event_matches.csv")
    args = parser.parse_args()
    config = load_config(args.config)
    manual_path = resolve_path(args.manual or config["paths"].get("manual_catalog"))
    automated_path = resolve_path(args.automated or config["paths"].get("automated_catalog"))
    if manual_path is None or automated_path is None:
        raise SystemExit("manual and automated catalogs must be supplied or confirmed in revision_config.yaml")
    manual = summarize_events(cluster_detections_if_needed(standardize_catalog(load_catalog(manual_path), "manual"), config))
    model = summarize_events(cluster_detections_if_needed(standardize_catalog(load_catalog(automated_path), "model"), config))
    output = resolve_path(args.output)
    assert output is not None
    output.parent.mkdir(parents=True, exist_ok=True)
    match_events(manual, model, config).to_csv(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
