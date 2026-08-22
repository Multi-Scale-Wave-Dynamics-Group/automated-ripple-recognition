#!/usr/bin/env python3
"""Compute provisional event motion-direction distributions in 30-degree bins."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from revision_utils import DEFAULT_CONFIG, ROOT, load_config, season_from_month, write_csv, write_text

SEASONS = ["Spring", "Summer", "Autumn", "Winter"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    frames = []
    for filename, source in (("standardized_manual_events.csv", "Manual"), ("standardized_automated_events.csv", "SE-CNN")):
        data = pd.read_csv(ROOT / "revision_outputs/source_data" / filename)
        data["start_time"] = pd.to_datetime(data.start_time)
        data["season"] = data.start_time.dt.month.map(lambda month: season_from_month(month, config["seasons"]))
        dx = data.last_x - data.first_x
        # Image y increases downward. Negate dy so 0=N, 90=E.
        dy_north = -(data.last_y - data.first_y)
        data["direction_deg"] = (np.degrees(np.arctan2(dx, dy_north)) + 360) % 360
        data.loc[(dx == 0) & (dy_north == 0), "direction_deg"] = np.nan
        data["direction_bin_start"] = (np.floor(data.direction_deg / 30) * 30).astype("Int64")
        data["source"] = source
        frames.append(data)
    all_directions = pd.concat(frames, ignore_index=True)
    counts = all_directions.dropna(subset=["direction_bin_start"]).groupby(["season", "source", "direction_bin_start"]).size().rename("count").reset_index()
    grid = pd.MultiIndex.from_product([SEASONS, ["Manual", "SE-CNN"], range(0, 360, 30)], names=["season", "source", "direction_bin_start"])
    counts = counts.set_index(["season", "source", "direction_bin_start"]).reindex(grid, fill_value=0).reset_index()
    counts["percentage"] = counts.groupby(["season", "source"])["count"].transform(lambda x: 100 * x / x.sum() if x.sum() else 0)
    write_csv(counts, "revision_outputs/metrics/direction_counts.csv")
    lines = ["# Direction summary", "", "Directions use first-to-last centroids from the provisional event linker; 0° is image north and angles increase clockwise.", ""]
    for season in SEASONS:
        for source in ("Manual", "SE-CNN"):
            sub = counts[(counts.season == season) & (counts.source == source)]
            n = int(sub["count"].sum())
            peak = sub.loc[sub["count"].idxmax()]
            warning = " Low n: descriptive only." if n < 30 else ""
            lines.append(f"- {season}, {source}: dominant {int(peak.direction_bin_start)}–{int(peak.direction_bin_start)+30}° ({peak.percentage:.1f}%, n={n}).{warning}")
    lines += ["", "Because the event linker is unconfirmed and image-axis direction has not been checked against geographic projection metadata, these distributions do not yet support strong physical interpretation."]
    write_text("\n".join(lines), "revision_outputs/diagnostics/direction_summary.md")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
