"""
Ripple Detection Statistics Analyzer (with Weighted Centroids + Geo Projection + dtype fixes)
--------------------------------------------------------------------------------------------------------
Reads:
  - softmax{year}.pkl
  - IMAGEDATA0 from .nc files

Outputs:
  - Region statistics CSV (per year)
  - Combined seasonal ripple location maps (both years)
"""

import os
import re
import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
from datetime import datetime
from skimage.measure import label, regionprops
from scipy.signal import windows
import cartopy.crs as ccrs

# ==============================================================
# CONFIGURATION
# ==============================================================
years = ["2003", "2004"]
prob_threshold = 0.9
min_area = 100
max_ecc = 0.95
dist_thresh = 20

# Geographic bounds (known for your camera FOV)
lon_min, lon_max = -107.8, -102.0
lat_min, lat_max =  38.6,   42.9


# ==============================================================
# HELPER FUNCTIONS
# ==============================================================
def smooth_hamm(softmax, mx, my, kx, ky, sx, sy):
    """Reconstruct full softmax using interpolation + Hamming smoothing."""
    softmax = np.asarray(softmax)

    jy, jx = softmax.shape
    x = (np.arange(jx) * sx) + (kx + 1) / 2
    y = (np.arange(jy) * sy) + (ky + 1) / 2

    tmp = np.zeros((my, jx))
    for i in range(jx):
        tmp[:, i] = np.interp(np.arange(1, my + 1), y, softmax[:, i])

    tmp1 = np.zeros((my, mx))
    for j in range(my):
        tmp1[j, :] = np.interp(np.arange(1, mx + 1), x, tmp[j, :])

    nx = int((kx - 1) / 4 + 1)
    ny = int((ky - 1) / 4 + 1)
    wx = windows.hamming(nx) / windows.hamming(nx).sum()
    wy = windows.hamming(ny) / windows.hamming(ny).sum()

    tmp2 = tmp1.copy()
    for i in range(mx - nx + 1):
        tmp2[:, i + (nx - 1) // 2] = tmp1[:, i : i + nx] @ wx

    data = tmp2.copy()
    for j in range(my - ny + 1):
        data[j + (ny - 1) // 2, :] = wy @ tmp2[j : j + ny, :]

    return data


def extract_time_from_filename(fname):
    patt = re.compile(r"(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})")
    base = os.path.basename(fname)
    m = patt.match(base)
    if m:
        yy, MM, dd, hh, mm, ss = m.groups()
        try:
            dt = datetime.strptime(f"20{yy}{MM}{dd}{hh}{mm}{ss}", "%Y%m%d%H%M%S")
        except:
            dt = None
        return {"YY": int(yy), "MM": int(MM), "DD": int(dd),
                "HH": int(hh), "mm": int(mm), "ss": int(ss), "datetime": dt}
    return {k: np.nan for k in ["YY","MM","DD","HH","mm","ss","datetime"]}


def assign_ripple_ids(df, dist_thresh=20):
    df = df.copy()
    df["ripple_id"] = -1
    next_id = 0

    for date, group in df.groupby("date"):
        coords = group[["centroid_x_full", "centroid_y_full"]].to_numpy()
        n = len(coords)
        assigned = np.zeros(n, bool)
        ripple_ids = np.full(n, -1)

        for i in range(n):
            if assigned[i]:
                continue
            ripple_ids[i] = next_id
            assigned[i] = True
            d = np.sqrt(((coords - coords[i])**2).sum(axis=1))
            neigh = np.where((d < dist_thresh) & (~assigned))[0]
            ripple_ids[neigh] = next_id
            assigned[neigh] = True
            next_id += 1

        df.loc[group.index, "ripple_id"] = ripple_ids

    return df


def probability_weighted_centroid(prob_map):
    prob = prob_map.astype(float)
    total = prob.sum()
    if total == 0:
        return np.nan, np.nan
    y_idx, x_idx = np.indices(prob.shape)
    return (x_idx * prob).sum() / total, (y_idx * prob).sum() / total


def get_season(month):
    """Assign season based on month."""
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    elif month in [9, 10, 11]:
        return "Fall"
    return None


# ==============================================================
# PROCESS EACH YEAR AND ACCUMULATE DATA
# ==============================================================
all_dfs = []
prob_accum_combined = None

for year in years:
    print(f"\n{'='*60}")
    print(f"Processing year: {year}")
    print(f"{'='*60}\n")
    
    outdir = f"ripple_stats_{year}"
    os.makedirs(outdir, exist_ok=True)
    
    # Load data
    with open(f"softmax{year}.pkl", "rb") as f:
        softdata = pickle.load(f)

    fnList = softdata["fnList"]
    softmax_list = softdata["softmax"]
    rippleLoc = softdata.get("rippleLoc", [None] * len(fnList))
    kx, ky, sx, sy = (softdata[k] for k in ["kx", "ky", "sx", "sy"])
    print(f"Loaded {len(fnList)} files for year {year}")

    # Process files
    stats_all = []
    prob_accum = None

    for i, fname in enumerate(fnList):
        print(fname)

        # Load image
        ds = xr.open_dataset(fname, engine="netcdf4")
        img = np.squeeze(ds["IMAGEDATA0"].values)
        ds.close()
        my, mx = img.shape

        # Load softmax robustly
        softmap = np.asarray(softmax_list[i])

        # Fix dtype=object problem
        if softmap.dtype == object:
            try:
                softmap = softmap.astype(float)
            except:
                softmap = np.array([[float(v) for v in row] for row in softmap], dtype=float)

        # Validate softmap
        if softmap.ndim != 2:
            print(f"❌ ERROR: softmap[{i}] is not 2D → skipping; shape={softmap.shape}")
            continue

        if not np.isfinite(softmap).all():
            softmap = np.nan_to_num(softmap, nan=0.0, posinf=0.0, neginf=0.0)

        # Reconstruct full-size probability map
        full_prob = smooth_hamm(softmap, mx, my, kx, ky, sx, sy)

        # Accumulate for this year
        prob_accum = full_prob.copy() if prob_accum is None else prob_accum + full_prob
        
        # Accumulate for combined years
        if prob_accum_combined is None:
            prob_accum_combined = full_prob.copy()
        else:
            prob_accum_combined = prob_accum_combined + full_prob

        # Detect ripple regions
        BW = full_prob > prob_threshold
        L = label(BW)
        props = regionprops(L, intensity_image=full_prob)
        if not props:
            continue

        time_info = extract_time_from_filename(fname)

        for region in props:
            if region.area < min_area or region.eccentricity > max_ecc:
                continue

            mask = (L == region.label)
            prob_region = full_prob * mask
            xw, yw = probability_weighted_centroid(prob_region)

            stats_all.append({
                "filename": os.path.basename(fname),
                "area": region.area,
                "eccentricity": region.eccentricity,
                "mean_intensity": region.mean_intensity,
                "max_intensity": region.max_intensity,
                "centroid_x_full": region.centroid[1],
                "centroid_y_full": region.centroid[0],
                "weighted_centroid_x": xw,
                "weighted_centroid_y": yw,
                **time_info,
            })

    # Save results for this year
    df = pd.DataFrame(stats_all)
    df["date"] = df["datetime"].dt.date
    df = assign_ripple_ids(df, dist_thresh=20)
    df["season"] = df["MM"].apply(get_season)
    
    df.to_csv(os.path.join(outdir, f"ripple_region_stats_{year}.csv"), index=False)
    print(f"Saved region statistics for {year}.")
    
    # Add to combined list
    all_dfs.append(df)

# ==============================================================
# COMBINE ALL YEARS
# ==============================================================
df_combined = pd.concat(all_dfs, ignore_index=True)
print(f"\n✅ Combined data from {len(years)} years: {len(df_combined)} total ripples")

# ==============================================================
# PROBABILITY CONTRIBUTION MAP (COMBINED)
# ==============================================================
pmin, pmax = np.percentile(prob_accum_combined, 1), np.percentile(prob_accum_combined, 99)
prob_norm = np.clip((prob_accum_combined - pmin) / (pmax - pmin), 0, 1)

H, W = prob_norm.shape
lon = np.linspace(lon_min, lon_max, W)
lat = np.linspace(lat_min, lat_max, H)
lon_grid, lat_grid = np.meshgrid(lon, lat)

# ==============================================================
# PLOT: RIPPLE LOCATIONS BY SEASON (COMBINED YEARS)
# ==============================================================
season_order = ["Spring", "Summer", "Fall","Winter"]

fig = plt.figure(figsize=(14, 12))

for i, season in enumerate(season_order, 1):
    ax = fig.add_subplot(2, 2, i, projection=ccrs.PlateCarree())
    
    # Filter data for this season
    season_df = df_combined[df_combined["season"] == season]
    
    if len(season_df) == 0:
        ax.set_title(f"{season} (No data)", fontsize=20)
        ax.coastlines()
        ax.gridlines(draw_labels=True)
        continue
    
    # Convert pixel coordinates to lat/lon
    lons = lon_min + (season_df["weighted_centroid_x"] / W) * (lon_max - lon_min)
    lats = lat_min + (season_df["weighted_centroid_y"] / H) * (lat_max - lat_min)
    
    # Plot background probability map
    ax.pcolormesh(
        lon_grid, lat_grid, prob_norm,
        cmap="gray", alpha=0.3, shading="auto",
        transform=ccrs.PlateCarree()
    )
    
    # Scatter plot of ripple locations
    scatter = ax.scatter(
        lons, lats,
        c=season_df["mean_intensity"],
        cmap="hot",
        s=50,
        alpha=0.6,
        edgecolors="black",
        linewidth=0.5,
        transform=ccrs.PlateCarree()
    )
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, orientation="vertical", pad=0.05, fraction=0.046)
    cbar.set_label("Mean Intensity", fontsize=20)
    
    # Add geographic features
    ax.coastlines()
    ax.gridlines(draw_labels=True, linestyle="--", alpha=0.5)
    
    # Title
    ax.set_title(f"{season} (n={len(season_df)})", fontsize=20, fontweight="bold")
    ax.set_xlabel("Longitude", fontsize=20)
    ax.set_ylabel("Latitude", fontsize=20)

plt.tight_layout()
plt.savefig(os.path.join(outdir,"ripple_locations_by_season_combined.png"), dpi=300)
plt.close()

print("✅ Saved combined seasonal ripple location maps.")
print("🎉 Analysis complete!")