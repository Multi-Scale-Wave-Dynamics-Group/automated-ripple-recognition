"""
Ripple Detection Statistics Analyzer (Full-Map Projection + Human Ripple Locations + Ripple ID Grouping)
--------------------------------------------------------------------------------------------------------
Processes RippleNet softmax outputs:
  - Reconstructs full-size probability maps (Hamming smoothing)
  - Detects ML ripple regions
  - Integrates human-identified ripple coordinates
  - Assigns unified ripple_id to both ML and human ripples
  - Generates daily ripple time series and probability maps
"""

import os
import re
import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
from datetime import datetime
from scipy.ndimage import rotate
from skimage.measure import label, regionprops
from scipy.signal import windows

# ==============================================================
# CONFIGURATION
# ==============================================================
years = ["2003", "2004"]
prob_threshold = 0.9
min_area = 100
max_ecc = 0.95
dist_thresh = 20
outdir = "ripple_stats"
os.makedirs(outdir, exist_ok=True)

# ==============================================================
# HELPER FUNCTIONS
# ==============================================================
def rotate_human_locs(locs, mx, my):
    """Rotate human ripple coordinates (x,y) to match 90° CCW rotation."""
    if locs is None or len(locs) == 0:
        return np.nan
    locs = np.array(locs)
    rotated = []
    if locs.ndim == 1:
        x, y = locs
        rotated.append((y, mx - x))
    else:
        for (x, y) in locs:
            rotated.append((y, mx - x))
    return rotated


def smooth_hamm(softmax, mx, my, kx, ky, sx, sy):
    """Reconstruct full-image softmax probability map using Hamming smoothing."""
    jy, jx = softmax.shape
    x = (np.arange(jx) * sx) + (kx + 1) / 2
    y = (np.arange(jy) * sy) + (ky + 1) / 2

    tmp = np.zeros((my, jx))
    for i in range(jx):
        tmp[:, i] = np.interp(np.arange(1, my + 1), y, softmax[:, i])

    tmp1 = np.zeros((my, mx))
    for j in range(my):
        tmp1[j, :] = np.interp(np.arange(1, mx + 1), x, tmp[j, :])

    data = tmp1.copy()

    nx = int((kx - 1) / 4 + 1)
    ny = int((ky - 1) / 4 + 1)
    wx = windows.hamming(nx); wx /= wx.sum()
    wy = windows.hamming(ny); wy /= wy.sum()

    tmp2 = data.copy()
    for i in range(mx - nx + 1):
        tmp2[:, i + (nx - 1)//2] = tmp1[:, i:i+nx] @ wx

    data = tmp2.copy()
    for j in range(my - ny + 1):
        data[j + (ny - 1)//2, :] = wy @ tmp2[j:j+ny, :]

    return data


def extract_time_from_filename(fname):
    pattern = re.compile(r'(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})')
    m = pattern.match(os.path.basename(fname))
    if not m:
        return {k: np.nan for k in ["YY","MM","DD","HH","mm","ss","datetime"]}

    yy, MM, dd, hh, mm, ss = m.groups()
    try:
        dt = datetime.strptime(f"20{yy}{MM}{dd}{hh}{mm}{ss}", "%Y%m%d%H%M%S")
    except ValueError:
        dt = None

    return {
        "YY": int(yy), "MM": int(MM), "DD": int(dd),
        "HH": int(hh), "mm": int(mm), "ss": int(ss),
        "datetime": dt,
    }


def assign_ripple_ids(df, dist_thresh=20):
    """Assign a ripple_id to ML + Human ripples based on centroid proximity."""
    df = df.copy()
    df["ripple_id"] = -1
    next_id = 0

    for date, group in df.groupby("date"):
        coords = group[["centroid_x_full", "centroid_y_full"]].to_numpy()
        n = len(coords)
        assigned = np.zeros(n, dtype=bool)
        ripple_ids = np.full(n, -1, dtype=int)

        for i in range(n):
            if assigned[i]:
                continue

            ripple_ids[i] = next_id
            assigned[i] = True

            dists = np.sqrt(np.sum((coords - coords[i])**2, axis=1))
            neighbors = np.where((dists < dist_thresh) & (~assigned))[0]

            ripple_ids[neighbors] = next_id
            assigned[neighbors] = True

            next_id += 1

        df.loc[group.index, "ripple_id"] = ripple_ids

    df["label"] = df["ripple_id"]
    return df


def probability_weighted_centroid(prob_map):
    prob = prob_map.astype(float)
    total = prob.sum()
    if total == 0:
        return np.nan, np.nan
    y_idx, x_idx = np.indices(prob.shape)
    return (x_idx * prob).sum() / total, (y_idx * prob).sum() / total


# ==============================================================
# LOAD softmax + human locs FOR ALL YEARS
# ==============================================================
all_fnList, all_softmax, all_rippleLoc = [], [], []
kx = ky = sx = sy = None

for yr in years:
    with open(f"softmax{yr}.pkl", "rb") as f:
        softdata = pickle.load(f)

    if kx is None:
        kx, ky, sx, sy = [softdata[k] for k in ["kx", "ky", "sx", "sy"]]

    all_fnList.extend(softdata["fnList"])
    all_softmax.extend(softdata["softmax"])
    all_rippleLoc.extend(softdata.get("rippleLoc", [None] * len(softdata["fnList"])))

    print(f"Loaded {len(softdata['fnList'])} files from {yr}")

nfiles = len(all_fnList)

# ==============================================================
# MAIN EXTRACTION LOOP (ML + Human ripples)
# ==============================================================
stats_all = []
prob_accum = None

for i, fname in enumerate(all_fnList):

    ds = xr.open_dataset(fname, engine="netcdf4")
    img = np.squeeze(ds["IMAGEDATA0"].values)
    ds.close()

    img = rotate(img, 90, reshape=False)
    my, mx = img.shape

    full_prob = smooth_hamm(np.array(all_softmax[i], float), mx, my, kx, ky, sx, sy)
    prob_accum = full_prob.copy() if prob_accum is None else prob_accum + full_prob

    BW = full_prob > prob_threshold
    L = label(BW)
    props = regionprops(L, intensity_image=full_prob)

    human_locs_rot = rotate_human_locs(all_rippleLoc[i], mx, my)
    
    time_info = extract_time_from_filename(fname)

    # --- ML DETECTIONS ---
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
            "human_rippleloc": human_locs_rot,
            "source": "ml",
            **time_info,
        })

    # --- HUMAN DETECTIONS (ONE ENTRY PER HUMAN POINT) ---
    if human_locs_rot is not np.nan:
        for (hx, hy) in human_locs_rot:
            stats_all.append({
                "filename": os.path.basename(fname),
                "area": np.nan,
                "eccentricity": np.nan,
                "mean_intensity": np.nan,
                "max_intensity": np.nan,
                "centroid_x_full": hx,
                "centroid_y_full": hy,
                "weighted_centroid_x": hx,
                "weighted_centroid_y": hy,
                "human_rippleloc": [(hx, hy)],
                "source": "human",
                **time_info,
            })

# ==============================================================
# SAVE RESULTS
# ==============================================================
df = pd.DataFrame(stats_all)
df["date"] = df["datetime"].dt.date

# Daily ML ripple count
daily_counts = df[df["source"]=="ml"].groupby("date")["centroid_x_full"].count()
daily_counts = daily_counts.reset_index(name="ml_ripples")

# Daily human count
df["num_human"] = df["source"].eq("human").astype(int)
daily_human = df.groupby("date")["num_human"].sum().reset_index(name="human_ripples")

# Assign combined ripple_id
df = assign_ripple_ids(df, dist_thresh=dist_thresh)

df.to_csv(os.path.join(outdir, "ripple_region_stats.csv"), index=False)

# ==============================================================
# VISUALIZATION — ML + Human Ripple Count Time Series
# ==============================================================
plt.figure(figsize=(14,6))

plt.plot(
    daily_counts["date"], 
    daily_counts["ml_ripples"],
    marker="o",
    color="teal",
    label="ML-Detected Ripples",
    markersize=10,
    linewidth=2
)

plt.plot(
    daily_human["date"],
    daily_human["human_ripples"],
    marker="*",
    color="red",
    label="Human-Identified Ripples",
    markersize=10,
    linewidth=2
)

# --- Font sizes here ---
plt.xlabel("Date (YYYY-MM)", fontsize=28)
plt.ylabel("Ripple Count", fontsize=28)
plt.title("Daily Ripple Counts: ML vs Human", fontsize=30)

plt.xticks(fontsize=20)
plt.yticks(fontsize=20)

plt.legend(fontsize=20)
plt.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig(os.path.join(outdir, "ripple_daily_timeseries_with_human.png"), dpi=300)
plt.close()

print("✓ Completed processing ML + human ripples with unified ripple IDs.")
print(f"Results saved in:  {outdir}/")


from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

def match_ripples_by_file(df, max_dist=50):
    """
    Match ML ripple detections to human ripple locations within each file.
    Uses one-to-one optimal assignment.
    """
    results = []

    for fname, group in df.groupby("filename"):
        ml = group[group["source"] == "ml"].copy()
        human = group[group["source"] == "human"].copy()

        ml["matched"] = False
        ml["matched_human_index"] = np.nan
        ml["match_distance"] = np.nan

        human["matched"] = False
        human["matched_ml_index"] = np.nan
        human["match_distance"] = np.nan

        if len(ml) > 0 and len(human) > 0:
            ml_coords = ml[["weighted_centroid_x", "weighted_centroid_y"]].to_numpy()
            human_coords = human[["centroid_x_full", "centroid_y_full"]].to_numpy()

            dist_matrix = cdist(ml_coords, human_coords)

            row_ind, col_ind = linear_sum_assignment(dist_matrix)

            for r, c in zip(row_ind, col_ind):
                dist = dist_matrix[r, c]
                if dist <= max_dist:
                    ml_idx = ml.index[r]
                    human_idx = human.index[c]

                    ml.loc[ml_idx, "matched"] = True
                    ml.loc[ml_idx, "matched_human_index"] = human_idx
                    ml.loc[ml_idx, "match_distance"] = dist

                    human.loc[human_idx, "matched"] = True
                    human.loc[human_idx, "matched_ml_index"] = ml_idx
                    human.loc[human_idx, "match_distance"] = dist

        results.append(ml)
        results.append(human)

    return pd.concat(results).sort_index()

matched_df = match_ripples_by_file(df, max_dist=dist_thresh)

ml_df = matched_df[matched_df["source"] == "ml"].copy()
human_df = matched_df[matched_df["source"] == "human"].copy()

true_positives = ml_df["matched"].sum()
false_positives = (~ml_df["matched"]).sum()
false_negatives = (~human_df["matched"]).sum()

precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else np.nan
recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else np.nan
mean_loc_error = ml_df.loc[ml_df["matched"], "match_distance"].mean()

print(f"TP: {true_positives}")
print(f"FP: {false_positives}")
print(f"FN: {false_negatives}")
print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
print(f"Mean localization error (pixels): {mean_loc_error:.2f}")