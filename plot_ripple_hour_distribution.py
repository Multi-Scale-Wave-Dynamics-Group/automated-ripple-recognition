"""
Seasonal Ripple Statistics (Model vs Human Overlay)
---------------------------------------------------
Produces 4 plot groups:

  1) Seasonal total ripple counts (Model vs Human)
  2) Seasonal lifetime distribution (2×2; Model vs Human)
  3) Seasonal LT distribution (2×2; Model vs Human)
  4) Seasonal moving direction distribution (2×2; Model vs Human, binned)

Human annotations supported in TWO formats:
  A) Original time-only format (your old loader):
       <9-digit-code>
     e.g. 309050524
  B) Time + centroid format (the file you pasted):
       <9-digit-code> <x> <y>
     e.g. 309050524 267 187

Direction for Human is computed from centroid tracks PER-DATE:
  - Sort all human points by time within each date
  - Convert consecutive points to angles
  - Bin angles into 30° sectors (same as model)
  - Compare % distributions per season (Model vs Human)

NOTE:
  - Model direction is computed per ripple_id using first vs last centroid.
  - Human direction is computed from consecutive human points within each date
    (since human file has no ripple_id).

Author: merged + fixed version
"""

import os
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# CONFIGURATION
# =====================================================
years = ["2003", "2004"]
base_dir = "."
out_dir = "seasonal_plots"
os.makedirs(out_dir, exist_ok=True)

save_fig_total = os.path.join(out_dir, f"ripple_seasonal_total_{'_'.join(years)}.png")
save_fig_lifetime = os.path.join(out_dir, f"ripple_seasonal_lifetime_{'_'.join(years)}.png")
save_fig_lt = os.path.join(out_dir, f"ripple_seasonal_lt_{'_'.join(years)}.png")
save_fig_dir = os.path.join(out_dir, f"ripple_seasonal_direction_{'_'.join(years)}.png")

# =====================================================
# SEASON MAPPING
# =====================================================
def get_season(month: int) -> str:
    if month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    elif month in [9, 10, 11]:
        return "Autumn"
    else:
        return "Winter"

season_order = ["Spring", "Summer", "Autumn", "Winter"]

# =====================================================
# LOAD MODEL DETECTIONS
# =====================================================
all_df = []
for year in years:
    csv_path = os.path.join(base_dir, f"ripple_stats_{year}", f"ripple_region_stats_{year}.csv")
    df = pd.read_csv(csv_path, parse_dates=["datetime"])
    df["year"] = int(year)
    df["date"] = df["datetime"].dt.date
    all_df.append(df)

df_all = pd.concat(all_df, ignore_index=True)
df_all["datetime"] = pd.to_datetime(df_all["datetime"])

# Per-ripple start/end/lifetime
grp_model = df_all.groupby(["date", "ripple_id"])
ripple_info = pd.DataFrame(
    {
        "t_start": grp_model["datetime"].min(),
        "t_end": grp_model["datetime"].max(),
    }
).reset_index()

ripple_info["lifetime_min"] = (ripple_info["t_end"] - ripple_info["t_start"]).dt.total_seconds() / 60.0
ripple_info["month"] = ripple_info["t_start"].dt.month
ripple_info["season"] = pd.Categorical(
    ripple_info["month"].apply(get_season),
    categories=season_order,
    ordered=True,
)

# =====================================================
# LOAD HUMAN ANNOTATIONS (supports 1-col or 3-col)
# =====================================================
def _parse_human_code_to_dt(code: str, year_prefix: str) -> datetime:
    """
    code is 9 digits like: 309050524
    interpreted as: [unused][MM][DD][HH][MIN]
    """
    MM = int(code[1:3])
    DD = int(code[3:5])
    HH = int(code[5:7])
    MIN = int(code[7:9])

    dt_utc = datetime.strptime(
        f"{year_prefix}{MM:02d}{DD:02d}{HH:02d}{MIN:02d}00",
        "%Y%m%d%H%M%S",
    )
    # convert to local (for LT plots)
    dt_local = dt_utc.replace(tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo("America/Denver"))
    return dt_local

def load_human_annotations_flexible(path: str, year_prefix: str) -> pd.DataFrame:
    """
    Accepts:
      - "code"
      - "code x y"
    Returns columns:
      datetime_local, LT_hour, month, date_local, x, y
    x,y may be NaN if not provided.
    """
    recs = []
    if not os.path.exists(path):
        return pd.DataFrame()

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()

            code = parts[0]
            if not re.match(r"^\d{9}$", code):
                continue

            dt_local = _parse_human_code_to_dt(code, year_prefix)

            x = float(parts[1]) if len(parts) >= 3 else np.nan
            y = float(parts[2]) if len(parts) >= 3 else np.nan

            recs.append(
                {
                    "datetime_local": dt_local,
                    "LT_hour": dt_local.hour,
                    "month": int(code[1:3]),
                    "date_local": dt_local.date(),
                    "x": x,
                    "y": y,
                }
            )

    out = pd.DataFrame(recs)
    if not out.empty:
        out["season"] = pd.Categorical(
            out["month"].apply(get_season),
            categories=season_order,
            ordered=True,
        )
    return out

human_df = pd.concat(
    [
        load_human_annotations_flexible("ripple_locations2003.dat", "2003"),
        load_human_annotations_flexible("ripple_locations2004.dat", "2004"),
    ],
    ignore_index=True,
)

# =====================================================
# PLOT STYLE
# =====================================================
plt.rcParams.update(
    {
        "figure.figsize": (14, 10),
        "axes.titlesize": 22,
        "axes.labelsize": 18,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
    }
)

# =====================================================
# PLOT 1: SEASONAL TOTAL COUNTS
# =====================================================
summary = ripple_info.groupby("season").size().reindex(season_order)

human_counts = (
    human_df.groupby("season").size().reindex(season_order)
    if not human_df.empty
    else pd.Series(0, index=season_order)
)

plt.figure(figsize=(8, 6))
xpos = np.arange(len(season_order))
w = 0.35

plt.bar(xpos - w / 2, summary.values, w, color="seagreen", edgecolor="black", label="Model")
plt.bar(xpos + w / 2, human_counts.values, w, color="red", edgecolor="black", label="Human")

plt.xticks(xpos, season_order)
plt.ylabel("Ripple Count")
plt.title("Seasonal Ripple Counts")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.savefig(save_fig_total, dpi=300)
plt.close()

# =====================================================
# PLOT 2: LIFETIME DISTRIBUTION (2×2)
# =====================================================
bins = [0, 5, 10, 20, 40, 60, 120, np.inf]
bin_labels = ["0–5", "5–10", "10–20", "20–40", "40–60", "60–120", "120+"]

ripple_info["life_bin"] = pd.cut(
    ripple_info["lifetime_min"], bins=bins, labels=bin_labels, include_lowest=True
)

model_life_counts = (
    ripple_info.groupby(["season", "life_bin"], observed=False).size().unstack(fill_value=0)
)
model_life_counts = model_life_counts.reindex(index=season_order, columns=bin_labels, fill_value=0)

# Human has no lifetime in file -> by convention count everything into first bin (same as your original script)
if not human_df.empty:
    human_df["life_bin"] = bin_labels[0]
    human_life_counts = (
        human_df.groupby(["season", "life_bin"], observed=False).size().unstack(fill_value=0)
    )
    human_life_counts = human_life_counts.reindex(index=season_order, columns=bin_labels, fill_value=0)
else:
    human_life_counts = pd.DataFrame(0, index=season_order, columns=bin_labels)

fig, axes = plt.subplots(2, 2)
axes = axes.flatten()
x = np.arange(len(bin_labels))

for i, season in enumerate(season_order):
    ax = axes[i]
    ax.bar(x - w / 2, model_life_counts.loc[season], w, color="seagreen", edgecolor="black", label="Model")
    ax.bar(x + w / 2, human_life_counts.loc[season], w, color="red", edgecolor="black", label="Human")

    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, rotation=45)
    ax.set_title(season)
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    if i == 0:
        ax.legend()

plt.tight_layout()
plt.savefig(save_fig_lifetime, dpi=300)
plt.close()

# =====================================================
# PLOT 3: LT DISTRIBUTION (2×2)
# =====================================================
ordered_hours = [17, 18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6]
fig, axes = plt.subplots(2, 2)
axes = axes.flatten()

for i, season in enumerate(season_order):
    ax = axes[i]

    sub = ripple_info[ripple_info["season"] == season]

    # model t_start is naive UTC; localize then convert
    model_counts = (
        sub["t_start"]
        .dt.tz_localize("UTC")
        .dt.tz_convert("America/Denver")
        .dt.hour.value_counts()
    )
    model_vec = [model_counts.get(h, 0) for h in ordered_hours]

    if not human_df.empty:
        sub_h = human_df[human_df["season"] == season]
        human_counts_hr = sub_h["LT_hour"].value_counts()
        human_vec = [human_counts_hr.get(h, 0) for h in ordered_hours]
    else:
        human_vec = [0] * len(ordered_hours)

    xpos = np.arange(len(ordered_hours))

    ax.bar(xpos - w / 2, model_vec, w, color="seagreen", edgecolor="black", label="Model")
    ax.bar(xpos + w / 2, human_vec, w, color="red", edgecolor="black", label="Human")

    ax.set_xticks(xpos)
    ax.set_xticklabels(ordered_hours, rotation=45)
    ax.set_title(season)
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    if i == 0:
        ax.legend()

plt.tight_layout()
plt.savefig(save_fig_lt, dpi=300)
plt.close()

# =====================================================
# PLOT 4: MOVING DIRECTION (Model vs Human) (2×2)
# =====================================================

# ---- Model direction per ripple (first vs last centroid) ----
motion_records = []
for (date, rid), group in df_all.groupby(["date", "ripple_id"]):
    group = group.sort_values("datetime")
    if len(group) < 2:
        continue

    x1 = group.iloc[0]["centroid_x_full"]
    y1 = group.iloc[0]["centroid_y_full"]
    x2 = group.iloc[-1]["centroid_x_full"]
    y2 = group.iloc[-1]["centroid_y_full"]

    dx = x2 - x1
    dy = -(y2 - y1)  # invert image y-axis so "up" is north

    angle = np.degrees(np.arctan2(dx, dy))
    angle = (angle + 360) % 360

    motion_records.append({"date": date, "ripple_id": rid, "angle_deg": angle})

motion_df = pd.DataFrame(motion_records)

model_dir = ripple_info.merge(motion_df, on=["date", "ripple_id"], how="left")
model_dir = model_dir.dropna(subset=["angle_deg"]).copy()

# ---- Human direction from consecutive points within each date ----
human_dir_angles = []
if not human_df.empty and human_df[["x", "y"]].notna().all(axis=1).any():
    human_xy = human_df.dropna(subset=["x", "y"]).copy()
    human_xy = human_xy.sort_values("datetime_local")

    for date_local, g in human_xy.groupby("date_local"):
        g = g.sort_values("datetime_local")
        if len(g) < 2:
            continue

        xs = g["x"].to_numpy()
        ys = g["y"].to_numpy()

        dx = np.diff(xs)
        dy = -np.diff(ys)  # invert image y-axis

        angles = (np.degrees(np.arctan2(dx, dy)) + 360) % 360

        # attach season for this date (use month from first row)
        season = g.iloc[0]["season"]
        for a in angles:
            human_dir_angles.append({"season": season, "angle_deg": a})

human_dir = pd.DataFrame(human_dir_angles)

# ---- Bin + percent ----
sector_width = 30
direction_bins = np.arange(0, 360, sector_width)

def bin_angles_to_percent(df_angles: pd.DataFrame, season_col="season") -> pd.DataFrame:
    """
    df_angles must have columns: season_col, angle_deg
    returns percent per season x dir_bin
    """
    if df_angles.empty:
        out = pd.DataFrame(0.0, index=season_order, columns=direction_bins)
        return out

    tmp = df_angles.copy()
    tmp["dir_bin"] = (tmp["angle_deg"] // sector_width) * sector_width
    counts = tmp.groupby([season_col, "dir_bin"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=season_order, columns=direction_bins, fill_value=0)
    pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
    return pct.fillna(0.0)

model_dir_percent = bin_angles_to_percent(model_dir, season_col="season")
human_dir_percent = bin_angles_to_percent(human_dir, season_col="season")

# totals for titles
model_dir_counts = (
    model_dir.assign(dir_bin=(model_dir["angle_deg"] // sector_width) * sector_width)
    .groupby(["season", "dir_bin"]).size().unstack(fill_value=0)
    .reindex(index=season_order, columns=direction_bins, fill_value=0)
)
human_dir_counts = (
    human_dir.assign(dir_bin=(human_dir["angle_deg"] // sector_width) * sector_width)
    .groupby(["season", "dir_bin"]).size().unstack(fill_value=0)
    .reindex(index=season_order, columns=direction_bins, fill_value=0)
    if not human_dir.empty
    else pd.DataFrame(0, index=season_order, columns=direction_bins)
)

# ---- Plot (2×2) with overlay bars (Model vs Human) ----
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

bar_width = 12  # narrower so two bars fit inside each 30° bin

for i, season in enumerate(season_order):
    ax = axes[i]

    mvals = model_dir_percent.loc[season].to_numpy()
    hvals = human_dir_percent.loc[season].to_numpy()

    # two bars per bin: shift left/right
    ax.bar(direction_bins - bar_width / 2, mvals, width=bar_width,
           color="seagreen", edgecolor="black", label="Model")
    ax.bar(direction_bins + bar_width / 2, hvals, width=bar_width,
           color="red", edgecolor="black", label="Human")

    mtotal = int(model_dir_counts.loc[season].sum())
    htotal = int(human_dir_counts.loc[season].sum())

    ax.set_title(f"{season} \n (Model n={mtotal}, Human n={htotal})")
    ax.set_ylabel("Percentage (%)")
    ax.set_xlabel("Moving Direction")
    ax.set_xticks([0, 90, 180, 270])
    ax.set_xticklabels(["N", "E", "S", "W"])
    ax.set_xlim(-10, 360)

    ymax = max(mvals.max(), hvals.max())
    ax.set_ylim(0, max(ymax + 5, 25))

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    if i == 0:
        ax.legend()

plt.tight_layout()
plt.savefig(save_fig_dir, dpi=300)
plt.close()

print("All plots generated successfully:")
print(" -", save_fig_total)
print(" -", save_fig_lifetime)
print(" -", save_fig_lt)
print(" -", save_fig_dir)