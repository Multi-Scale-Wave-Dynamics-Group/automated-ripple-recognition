import os
import re
import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
from datetime import datetime
from scipy.ndimage import rotate
from skimage.measure import label, regionprops
from scipy.signal import windows
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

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
        rotated.append((int(y), int(mx - x)))
    else:
        for (x, y) in locs:
            rotated.append((int(y), int(mx - x)))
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
    wx = windows.hamming(nx)
    wy = windows.hamming(ny)
    wx /= wx.sum()
    wy /= wy.sum()

    tmp2 = data.copy()
    for i in range(mx - nx + 1):
        tmp2[:, i + (nx - 1) // 2] = tmp1[:, i:i + nx] @ wx

    data = tmp2.copy()
    for j in range(my - ny + 1):
        data[j + (ny - 1) // 2, :] = wy @ tmp2[j:j + ny, :]

    return data


def extract_time_from_filename(fname):
    pattern = re.compile(r'(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})')
    m = pattern.match(os.path.basename(fname))
    if not m:
        return {k: np.nan for k in ["YY", "MM", "DD", "HH", "mm", "ss", "datetime"]}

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
    """Assign a ripple_id to ML + Human ripples based on centroid proximity within each date."""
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

            dists = np.sqrt(np.sum((coords - coords[i]) ** 2, axis=1))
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


def flatten_pixel_lists(pixel_lists):
    """Flatten list of ripple pixel lists into one list of pixels."""
    out = []
    for ripple_pixels in pixel_lists:
        if isinstance(ripple_pixels, list):
            out.extend(ripple_pixels)
    return out


# ==============================================================
# LOAD SOFTMAX + HUMAN LOCS FOR ALL YEARS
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
# MAIN EXTRACTION LOOP (ML + HUMAN RIPPLES)
# ==============================================================
stats_all = []
prob_accum = None

for i, fname in enumerate(all_fnList):
    print(f"Processing {i+1}/{nfiles}: {os.path.basename(fname)}")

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
    ml_region_counter = 0
    for region in props:
        if region.area < min_area or region.eccentricity > max_ecc:
            continue

        mask = (L == region.label)
        prob_region = full_prob * mask
        xw, yw = probability_weighted_centroid(prob_region)

        ys, xs = np.where(mask)
        pixel_coords = [(int(x), int(y)) for x, y in zip(xs, ys)]

        ml_region_counter += 1

        stats_all.append({
            "filename": os.path.basename(fname),
            "date_file": os.path.basename(fname),
            "ml_region_in_file": ml_region_counter,
            "area": int(region.area),
            "eccentricity": float(region.eccentricity),
            "mean_intensity": float(region.mean_intensity),
            "max_intensity": float(region.max_intensity),
            "centroid_x_full": float(region.centroid[1]),
            "centroid_y_full": float(region.centroid[0]),
            "weighted_centroid_x": float(xw),
            "weighted_centroid_y": float(yw),
            "pixel_coords": pixel_coords,              # full list of ripple pixels
            "pixel_count": len(pixel_coords),
            "human_rippleloc": human_locs_rot,
            "source": "ml",
            **time_info,
        })

    # --- HUMAN DETECTIONS (ONE ENTRY PER HUMAN POINT) ---
    if not (isinstance(human_locs_rot, float) and np.isnan(human_locs_rot)):
        for j, (hx, hy) in enumerate(human_locs_rot, start=1):
            stats_all.append({
                "filename": os.path.basename(fname),
                "date_file": os.path.basename(fname),
                "ml_region_in_file": np.nan,
                "area": np.nan,
                "eccentricity": np.nan,
                "mean_intensity": np.nan,
                "max_intensity": np.nan,
                "centroid_x_full": float(hx),
                "centroid_y_full": float(hy),
                "weighted_centroid_x": float(hx),
                "weighted_centroid_y": float(hy),
                "pixel_coords": np.nan,
                "pixel_count": np.nan,
                "human_rippleloc": [(int(hx), int(hy))],
                "source": "human",
                **time_info,
            })

# ==============================================================
# BUILD DATAFRAME
# ==============================================================
df = pd.DataFrame(stats_all)
df["date"] = pd.to_datetime(df["datetime"]).dt.date

# Assign combined ripple_id
df = assign_ripple_ids(df, dist_thresh=dist_thresh)

# ==============================================================
# DAILY COUNTS
# ==============================================================
daily_counts = (
    df[df["source"] == "ml"]
    .groupby("date")["centroid_x_full"]
    .count()
    .reset_index(name="ml_ripples")
)

df["num_human"] = df["source"].eq("human").astype(int)
daily_human = (
    df.groupby("date")["num_human"]
    .sum()
    .reset_index(name="human_ripples")
)

# ==============================================================
# MATCH ML TO HUMAN
# ==============================================================
matched_df = match_ripples_by_file(df, max_dist=dist_thresh)

# ==============================================================
# CLEAR CROSS-VALIDATION TABLES
# ==============================================================
ml_matched = matched_df[matched_df["source"] == "ml"].copy()
human_matched = matched_df[matched_df["source"] == "human"].copy()

# ---------- ML summary table ----------
ml_summary = ml_matched[[
    "date",
    "filename",
    "ripple_id",
    "ml_region_in_file",
    "weighted_centroid_x",
    "weighted_centroid_y",
    "pixel_count",
    "matched",
    "matched_human_index",
    "match_distance"
]].copy()

ml_summary = ml_summary.rename(columns={
    "weighted_centroid_x": "ml_x",
    "weighted_centroid_y": "ml_y"
})

# Add matched human coordinates directly into ML table
ml_summary["human_x"] = np.nan
ml_summary["human_y"] = np.nan

for idx, row in ml_summary.iterrows():
    human_idx = row["matched_human_index"]
    if pd.notna(human_idx):
        human_idx = int(human_idx)
        ml_summary.loc[idx, "human_x"] = human_matched.loc[human_idx, "centroid_x_full"]
        ml_summary.loc[idx, "human_y"] = human_matched.loc[human_idx, "centroid_y_full"]

ml_summary["validation_result"] = np.where(
    ml_summary["matched"], "TP", "FP"
)

# ---------- Human summary table ----------
human_summary = human_matched[[
    "date",
    "filename",
    "ripple_id",
    "centroid_x_full",
    "centroid_y_full",
    "matched",
    "matched_ml_index",
    "match_distance"
]].copy()

human_summary = human_summary.rename(columns={
    "centroid_x_full": "human_x",
    "centroid_y_full": "human_y"
})

human_summary["ml_x"] = np.nan
human_summary["ml_y"] = np.nan

for idx, row in human_summary.iterrows():
    ml_idx = row["matched_ml_index"]
    if pd.notna(ml_idx):
        ml_idx = int(ml_idx)
        human_summary.loc[idx, "ml_x"] = ml_matched.loc[ml_idx, "weighted_centroid_x"]
        human_summary.loc[idx, "ml_y"] = ml_matched.loc[ml_idx, "weighted_centroid_y"]

human_summary["validation_result"] = np.where(
    human_summary["matched"], "TP", "FN"
)

# ---------- Combined readable comparison table ----------
comparison_rows = []

for fname, group in matched_df.groupby("filename"):
    date_val = group["date"].iloc[0]

    ml_group = group[group["source"] == "ml"]
    human_group = group[group["source"] == "human"]

    # one row per ML ripple
    for idx, row in ml_group.iterrows():
        matched_human_x = np.nan
        matched_human_y = np.nan

        if pd.notna(row["matched_human_index"]):
            hidx = int(row["matched_human_index"])
            matched_human_x = matched_df.loc[hidx, "centroid_x_full"]
            matched_human_y = matched_df.loc[hidx, "centroid_y_full"]

        comparison_rows.append({
            "date": date_val,
            "filename": fname,
            "entry_type": "ml",
            "ripple_id": row["ripple_id"],
            "ml_region_in_file": row["ml_region_in_file"],
            "ml_x": row["weighted_centroid_x"],
            "ml_y": row["weighted_centroid_y"],
            "human_x": matched_human_x,
            "human_y": matched_human_y,
            "matched": row["matched"],
            "match_distance": row["match_distance"],
            "validation_result": "TP" if row["matched"] else "FP",
            "pixel_count": row["pixel_count"]
        })

    # one row per human ripple
    for idx, row in human_group.iterrows():
        matched_ml_x = np.nan
        matched_ml_y = np.nan

        if pd.notna(row["matched_ml_index"]):
            midx = int(row["matched_ml_index"])
            matched_ml_x = matched_df.loc[midx, "weighted_centroid_x"]
            matched_ml_y = matched_df.loc[midx, "weighted_centroid_y"]

        comparison_rows.append({
            "date": date_val,
            "filename": fname,
            "entry_type": "human",
            "ripple_id": row["ripple_id"],
            "ml_region_in_file": np.nan,
            "ml_x": matched_ml_x,
            "ml_y": matched_ml_y,
            "human_x": row["centroid_x_full"],
            "human_y": row["centroid_y_full"],
            "matched": row["matched"],
            "match_distance": row["match_distance"],
            "validation_result": "TP" if row["matched"] else "FN",
            "pixel_count": np.nan
        })

comparison_df = pd.DataFrame(comparison_rows)

# sort for readability
comparison_df = comparison_df.sort_values(
    by=["date", "filename", "entry_type", "ripple_id"],
    na_position="last"
).reset_index(drop=True)

# save
ml_summary.to_csv(os.path.join(outdir, "ml_ripple_validation_summary.csv"), index=False)
human_summary.to_csv(os.path.join(outdir, "human_ripple_validation_summary.csv"), index=False)
comparison_df.to_csv(os.path.join(outdir, "daily_ripple_comparison.csv"), index=False)

ml_summary.to_pickle(os.path.join(outdir, "ml_ripple_validation_summary.pkl"))
human_summary.to_pickle(os.path.join(outdir, "human_ripple_validation_summary.pkl"))
comparison_df.to_pickle(os.path.join(outdir, "daily_ripple_comparison.pkl"))
ml_df = matched_df[matched_df["source"] == "ml"].copy()
human_df = matched_df[matched_df["source"] == "human"].copy()

true_positives = int(ml_df["matched"].sum())
false_positives = int((~ml_df["matched"]).sum())
false_negatives = int((~human_df["matched"]).sum())

precision = (
    true_positives / (true_positives + false_positives)
    if (true_positives + false_positives) > 0 else np.nan
)
recall = (
    true_positives / (true_positives + false_negatives)
    if (true_positives + false_negatives) > 0 else np.nan
)
mean_loc_error = ml_df.loc[ml_df["matched"], "match_distance"].mean()

# ==============================================================
# EXPORT RIPPLE PIXELS BY FILE
# ==============================================================
ml_only = df[df["source"] == "ml"].copy()

pixels_by_file = ml_only[[
    "filename",
    "date",
    "ripple_id",
    "ml_region_in_file",
    "pixel_count",
    "pixel_coords"
]].copy()

# JSON string version for CSV
pixels_by_file["pixel_coords_json"] = pixels_by_file["pixel_coords"].apply(json.dumps)

# ==============================================================
# EXPORT RIPPLE PIXELS BY DAY
# Each row = one ripple on one day
# ==============================================================
pixels_by_day_ripple = (
    ml_only.groupby(["date", "ripple_id"], as_index=False)
    .agg({
        "filename": lambda x: list(x),
        "pixel_coords": "first",
        "pixel_count": "first",
        "weighted_centroid_x": "first",
        "weighted_centroid_y": "first",
        "area": "first",
    })
)

pixels_by_day_ripple["pixel_coords_json"] = pixels_by_day_ripple["pixel_coords"].apply(json.dumps)

# ==============================================================
# EXPORT ALL PIXELS MERGED PER DAY
# ==============================================================
pixels_merged_by_day = (
    ml_only.groupby("date", as_index=False)
    .agg({
        "pixel_coords": lambda s: flatten_pixel_lists(list(s))
    })
)

pixels_merged_by_day["total_pixel_count"] = pixels_merged_by_day["pixel_coords"].apply(len)
pixels_merged_by_day["pixel_coords_json"] = pixels_merged_by_day["pixel_coords"].apply(json.dumps)

# ==============================================================
# SAVE RESULTS
# ==============================================================
# Preserve full Python objects
df.to_pickle(os.path.join(outdir, "ripple_region_stats.pkl"))
matched_df.to_pickle(os.path.join(outdir, "ripple_region_stats_matched.pkl"))
pixels_by_file.to_pickle(os.path.join(outdir, "ripple_pixels_by_file.pkl"))
pixels_by_day_ripple.to_pickle(os.path.join(outdir, "ripple_pixels_by_day_and_ripple.pkl"))
pixels_merged_by_day.to_pickle(os.path.join(outdir, "ripple_pixels_merged_by_day.pkl"))

# CSV-safe exports
df_csv = df.copy()
df_csv["pixel_coords"] = df_csv["pixel_coords"].apply(
    lambda x: json.dumps(x) if isinstance(x, list) else ""
)
df_csv["human_rippleloc"] = df_csv["human_rippleloc"].apply(
    lambda x: json.dumps(x) if isinstance(x, list) else ""
)
df_csv.to_csv(os.path.join(outdir, "ripple_region_stats.csv"), index=False)

matched_csv = matched_df.copy()
matched_csv["pixel_coords"] = matched_csv["pixel_coords"].apply(
    lambda x: json.dumps(x) if isinstance(x, list) else ""
)
matched_csv["human_rippleloc"] = matched_csv["human_rippleloc"].apply(
    lambda x: json.dumps(x) if isinstance(x, list) else ""
)
matched_csv.to_csv(os.path.join(outdir, "ripple_region_stats_matched.csv"), index=False)

pixels_by_file.drop(columns=["pixel_coords"]).to_csv(
    os.path.join(outdir, "ripple_pixels_by_file.csv"), index=False
)

pixels_by_day_ripple.drop(columns=["pixel_coords"]).to_csv(
    os.path.join(outdir, "ripple_pixels_by_day_and_ripple.csv"), index=False
)

pixels_merged_by_day.drop(columns=["pixel_coords"]).to_csv(
    os.path.join(outdir, "ripple_pixels_merged_by_day.csv"), index=False
)

# ==============================================================
# VISUALIZATION — ML + HUMAN RIPPLE COUNT TIME SERIES
# ==============================================================
plt.figure(figsize=(14, 6))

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

# ==============================================================
# PRINT SUMMARY
# ==============================================================
print("\n✓ Completed processing ML + human ripples with unified ripple IDs.")
print(f"Results saved in: {outdir}/")

print("\nMatching statistics:")
print(f"TP: {true_positives}")
print(f"FP: {false_positives}")
print(f"FN: {false_negatives}")
print(f"Precision: {precision:.3f}" if not np.isnan(precision) else "Precision: nan")
print(f"Recall: {recall:.3f}" if not np.isnan(recall) else "Recall: nan")
print(
    f"Mean localization error (pixels): {mean_loc_error:.2f}"
    if not np.isnan(mean_loc_error)
    else "Mean localization error (pixels): nan"
)

print("\nSaved pixel-location outputs:")
print(" - ripple_pixels_by_file.pkl / .csv")
print(" - ripple_pixels_by_day_and_ripple.pkl / .csv")
print(" - ripple_pixels_merged_by_day.pkl / .csv")