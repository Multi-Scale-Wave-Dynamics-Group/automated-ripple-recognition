#!/usr/bin/env python3
"""Compute seasonal and local-time event statistics from standardized events."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from revision_utils import DEFAULT_CONFIG, ROOT, latex_table, load_config, season_from_month, write_csv, write_text

SEASON_ORDER = ["Spring", "Summer", "Autumn", "Winter"]


def _prepare(path: str, source: str, config: dict) -> pd.DataFrame:
    frame = pd.read_csv(ROOT / path)
    frame["start_time"] = pd.to_datetime(frame.start_time, errors="coerce", utc=True)
    # YRFS local civil time. DST-aware conversion avoids fixed-offset errors.
    frame["local_time"] = frame.start_time.dt.tz_convert("America/Denver")
    frame["season"] = frame.start_time.dt.month.map(lambda month: season_from_month(month, config["seasons"]))
    frame["source"] = source
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    manual = _prepare("revision_outputs/source_data/standardized_manual_events.csv", "Manual", config)
    model = _prepare("revision_outputs/source_data/standardized_automated_events.csv", "SE-CNN", config)
    events = pd.concat([manual, model], ignore_index=True)
    counts = events.groupby(["season", "source"]).size().unstack(fill_value=0).reindex(SEASON_ORDER, fill_value=0)
    for name in ("Manual", "SE-CNN"):
        if name not in counts:
            counts[name] = 0
    counts["difference"] = counts["SE-CNN"] - counts["Manual"]
    counts["percent_difference"] = np.where(counts.Manual > 0, 100 * counts.difference / counts.Manual, np.nan)
    model_only = pd.read_csv(ROOT / "revision_outputs/metrics/model_only_events.csv")
    manual_only = pd.read_csv(ROOT / "revision_outputs/metrics/manual_only_events.csv")
    for frame in (model_only, manual_only):
        frame["start_time"] = pd.to_datetime(frame.start_time, errors="coerce")
        frame["season"] = frame.start_time.dt.month.map(lambda month: season_from_month(month, config["seasons"]))
    mo = model_only.groupby("season").size().reindex(SEASON_ORDER, fill_value=0)
    ho = manual_only.groupby("season").size().reindex(SEASON_ORDER, fill_value=0)
    counts["model_only_events"] = mo
    counts["manual_only_events"] = ho
    counts["model_only_fraction"] = np.where(counts["SE-CNN"] > 0, mo / counts["SE-CNN"], np.nan)
    counts["manual_only_fraction"] = np.where(counts.Manual > 0, ho / counts.Manual, np.nan)
    seasonal = counts.rename_axis("season").reset_index()
    write_csv(seasonal, "revision_outputs/metrics/seasonal_counts.csv")
    write_text(latex_table(seasonal, "Seasonal event counts under the provisional event definition.", "tab:seasonal_counts"), "revision_outputs/tables/table_seasonal_counts.tex")
    events["local_hour"] = events.local_time.dt.hour
    local = events.groupby(["season", "local_hour", "source"]).size().rename("count").reset_index()
    grid = pd.MultiIndex.from_product([SEASON_ORDER, range(24), ["Manual", "SE-CNN"]], names=["season", "local_hour", "source"])
    local = local.set_index(["season", "local_hour", "source"]).reindex(grid, fill_value=0).reset_index()
    write_csv(local, "revision_outputs/metrics/local_time_counts.csv")
    peak_lines = ["# Local-time summary", "", "Counts use America/Denver civil time and the provisional event linker.", ""]
    for season in SEASON_ORDER:
        for source in ("Manual", "SE-CNN"):
            sub = local[(local.season == season) & (local.source == source)]
            peak = sub.loc[sub["count"].idxmax()]
            total = int(sub["count"].sum())
            warning = " Sample size is small; interpretation should be descriptive." if total < 30 else ""
            peak_lines.append(f"- {season}, {source}: peak {int(peak.local_hour):02d}:00 LT ({int(peak['count'])} events; n={total}).{warning}")
    write_text("\n".join(peak_lines), "revision_outputs/diagnostics/local_time_summary.md")
    total_excess = counts.difference.sum()
    autumn_excess = counts.loc["Autumn", "difference"]
    all_events = events.assign(date=events.start_time.dt.date)
    active = all_events.groupby(["season", "source"]).date.nunique().unstack(fill_value=0).reindex(SEASON_ORDER, fill_value=0)
    per_active = counts[["Manual", "SE-CNN"]].div(active.replace(0, np.nan))
    score_note = "Model scores are present in the derived catalog, but threshold-specific matched catalogs are required before attributing seasonal bias to score distributions."
    autumn = f"""# Autumn bias summary

Status: provisional event definition; no physical cause is inferred.

- Total automated-minus-manual excess: {int(total_excess)} events.
- Autumn automated-minus-manual excess: {int(autumn_excess)} events.
- Fraction of total positive excess associated with autumn: {autumn_excess / total_excess:.1%} if the signed total excess is used.
- Autumn active days: model {int(active.loc['Autumn', 'SE-CNN'])}, manual {int(active.loc['Autumn', 'Manual'])}.
- Autumn events per active day: model {per_active.loc['Autumn', 'SE-CNN']:.2f}, manual {per_active.loc['Autumn', 'Manual']:.2f}.
- Autumn model-only events: {int(counts.loc['Autumn', 'model_only_events'])}; manual-only events: {int(counts.loc['Autumn', 'manual_only_events'])}.

{score_note}
"""
    write_text(autumn, "revision_outputs/diagnostics/autumn_bias_summary.md")
    print(seasonal.to_string(index=False))


if __name__ == "__main__":
    main()
