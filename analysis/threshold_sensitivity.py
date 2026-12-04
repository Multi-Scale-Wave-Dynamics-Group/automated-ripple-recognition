#!/usr/bin/env python3
"""Re-extract 2003/2004 detections across model-score thresholds."""

from __future__ import annotations

import argparse
import os
import pickle
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.signal import windows
from skimage.measure import label, regionprops

from event_matching import cluster_detections_if_needed, compute_event_metrics, match_events, standardize_catalog, summarize_events
from revision_utils import DEFAULT_CONFIG, ROOT, finite_pearson, load_config, save_figure, season_from_month, write_csv, write_text


def smooth_hamm(softmax: np.ndarray, mx: int, my: int, kx: int, ky: int, sx: int, sy: int) -> np.ndarray:
    """Legacy probability-map interpolation and Hamming smoothing."""
    jy, jx = softmax.shape
    x = np.arange(jx) * sx + (kx + 1) / 2
    y = np.arange(jy) * sy + (ky + 1) / 2
    tmp = np.column_stack([np.interp(np.arange(1, my + 1), y, softmax[:, i]) for i in range(jx)])
    tmp1 = np.vstack([np.interp(np.arange(1, mx + 1), x, tmp[j]) for j in range(my)])
    nx, ny = int((kx - 1) / 4 + 1), int((ky - 1) / 4 + 1)
    wx, wy = windows.hamming(nx), windows.hamming(ny)
    wx, wy = wx / wx.sum(), wy / wy.sum()
    tmp2 = tmp1.copy()
    for i in range(mx - nx + 1):
        tmp2[:, i + (nx - 1) // 2] = tmp1[:, i : i + nx] @ wx
    result = tmp2.copy()
    for j in range(my - ny + 1):
        result[j + (ny - 1) // 2] = wy @ tmp2[j : j + ny]
    return result


def _timestamp(filename: str) -> pd.Timestamp:
    match = re.match(r"(\d{12})", Path(filename).name)
    return pd.to_datetime("20" + match.group(1), format="%Y%m%d%H%M%S") if match else pd.NaT


def extract_threshold_catalogs(thresholds: list[float], min_area: int = 100, max_ecc: float = 0.95) -> dict[float, pd.DataFrame]:
    rows = {threshold: [] for threshold in thresholds}
    for year in (2003, 2004):
        with (ROOT / f"softmax{year}.pkl").open("rb") as stream:
            stored = pickle.load(stream)
        kx, ky, sx, sy = (int(stored[name]) for name in ("kx", "ky", "sx", "sy"))
        for filename, softmap in zip(stored["fnList"], stored["softmax"], strict=True):
            with xr.open_dataset(filename) as dataset:
                image = np.squeeze(dataset["IMAGEDATA0"].values)
            my, mx = image.shape
            probability = smooth_hamm(np.asarray(softmap, float), mx, my, kx, ky, sx, sy)
            time = _timestamp(filename)
            for threshold in thresholds:
                labels = label(probability > threshold)
                regions = regionprops(labels, intensity_image=probability)
                for region_index, region in enumerate(regions):
                    if region.area < min_area or region.eccentricity > max_ecc:
                        continue
                    mask = labels == region.label
                    weighted = probability * mask
                    total = weighted.sum()
                    yy, xx = np.indices(weighted.shape)
                    wx = float((xx * weighted).sum() / total)
                    wy = float((yy * weighted).sum() / total)
                    rows[threshold].append({
                        "detection_id": f"t{threshold:.2f}_{year}_{Path(filename).stem}_{region_index}",
                        "filename": Path(filename).name,
                        "timestamp": time,
                        "centroid_x": wx,
                        "centroid_y": wy,
                        "score": float(region.max_intensity),
                        "area": int(region.area),
                        "source": "model",
                    })
    return {threshold: pd.DataFrame(records) for threshold, records in rows.items()}


def _daily(events: pd.DataFrame) -> pd.Series:
    return events.assign(date=pd.to_datetime(events.start_time).dt.date).groupby("date").size()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--use-cache", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    thresholds = [float(value) for value in config["detection"]["threshold_sweep"]]
    manual_detections = pd.read_csv(ROOT / "revision_outputs/source_data/standardized_manual_detections.csv")
    manual_events = summarize_events(cluster_detections_if_needed(standardize_catalog(manual_detections, "manual"), config), config["event_matching"]["cadence_minutes"])
    cache_dir = ROOT / "revision_outputs/source_data/threshold_catalogs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_ready = args.use_cache and all((cache_dir / f"detections_{threshold:.2f}.csv").exists() for threshold in thresholds)
    if cache_ready:
        catalogs = {threshold: pd.read_csv(cache_dir / f"detections_{threshold:.2f}.csv") for threshold in thresholds}
    else:
        catalogs = extract_threshold_catalogs(thresholds)
        for threshold, frame in catalogs.items():
            frame.to_csv(cache_dir / f"detections_{threshold:.2f}.csv", index=False)
    manual_daily = _daily(manual_events)
    records = []
    seasonal_records = []
    for threshold, detections in catalogs.items():
        events = summarize_events(cluster_detections_if_needed(standardize_catalog(detections, "model"), config), config["event_matching"]["cadence_minutes"])
        matches = match_events(manual_events, events, config)
        metric = compute_event_metrics(matches, manual_events, events)
        model_daily = _daily(events)
        dates = manual_daily.index.union(model_daily.index)
        r, p, _ = finite_pearson(manual_daily.reindex(dates, fill_value=0), model_daily.reindex(dates, fill_value=0))
        metric.update({"threshold": threshold, "daily_pearson_r": r, "daily_pearson_p": p})
        events["season"] = pd.to_datetime(events.start_time).dt.month.map(lambda month: season_from_month(month, config["seasons"]))
        manual_seasons = pd.to_datetime(manual_events.start_time).dt.month.map(lambda month: season_from_month(month, config["seasons"])).value_counts()
        model_seasons = events.season.value_counts()
        positive_excess = 0
        season_differences = {}
        for season in ("Spring", "Summer", "Autumn", "Winter"):
            manual_count, model_count = int(manual_seasons.get(season, 0)), int(model_seasons.get(season, 0))
            difference = model_count - manual_count
            positive_excess += max(difference, 0)
            season_differences[season] = difference
            seasonal_records.append({"threshold": threshold, "season": season, "manual_count": manual_count, "automated_count": model_count, "difference": difference, "percent_bias": 100 * difference / manual_count if manual_count else np.nan})
        metric["autumn_excess_fraction"] = max(season_differences["Autumn"], 0) / positive_excess if positive_excess else np.nan
        records.append(metric)
    metrics = pd.DataFrame(records).sort_values("threshold")
    seasonal = pd.DataFrame(seasonal_records)
    write_csv(metrics, "revision_outputs/metrics/threshold_sensitivity.csv")
    write_csv(seasonal, "revision_outputs/source_data/threshold_seasonal_counts.csv")
    colors = config["figures"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3), constrained_layout=True)
    axes[0, 0].plot(metrics.threshold, metrics.automated_events, marker="o", color=colors["color_model"])
    axes[0, 0].axhline(len(manual_events), color=colors["color_manual"], linestyle="--", label="Manual")
    axes[0, 0].set_title("(a) Automated event count", loc="left"); axes[0, 0].legend()
    axes[0, 1].plot(metrics.threshold, metrics.event_recovery_rate, marker="o", color=colors["color_manual_only"], label="Recovery")
    axes[0, 1].plot(metrics.threshold, metrics.automated_agreement, marker="s", color=colors["color_model_only"], label="Agreement")
    axes[0, 1].set_title("(b) Event agreement", loc="left"); axes[0, 1].legend()
    axes[1, 0].plot(metrics.threshold, metrics.model_only_events, marker="o", color=colors["color_model_only"])
    axes[1, 0].set_title("(c) Model-only events", loc="left")
    for season, color in zip(("Spring", "Summer", "Autumn", "Winter"), ("#56B4E9", "#F0E442", "#009E73", "#999999"), strict=True):
        sub = seasonal[seasonal.season == season]
        axes[1, 1].plot(sub.threshold, sub.percent_bias, marker=".", color=color, label=season)
    axes[1, 1].axhline(0, color="black", linewidth=1)
    axes[1, 1].set_title("(d) Seasonal count bias", loc="left"); axes[1, 1].legend(fontsize=6.5)
    for ax in axes.ravel(): ax.set_xlabel("Score threshold"); ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Events"); axes[0, 1].set_ylabel("Fraction"); axes[1, 0].set_ylabel("Events"); axes[1, 1].set_ylabel("Percent")
    save_figure(fig, "revision_outputs/figures/figS2_threshold_sensitivity", config)
    summary = """# Threshold sensitivity summary

Stored 2003/2004 sliding-window score maps were reprocessed at all requested thresholds using the legacy interpolation, Hamming smoothing, minimum area (100 pixels), and maximum eccentricity (0.95). Events and matches use the explicitly provisional linker documented in `event_matching_definition.md`; therefore absolute event-recovery values are not manuscript-ready until that rule is confirmed. Softmax outputs are treated as model scores, not calibrated probabilities.

The sensitivity table quantifies how counts, recovery, agreement, model-only events, daily correlation, seasonal bias, and the autumn excess fraction vary with threshold. This isolates threshold dependence within one saved score-map set, but it does not isolate CNN architecture from MAD preprocessing.
"""
    write_text(summary, "revision_outputs/diagnostics/threshold_sensitivity_summary.md")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
