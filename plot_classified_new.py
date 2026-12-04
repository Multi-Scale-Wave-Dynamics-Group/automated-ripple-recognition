#!/usr/bin/env python3
"""
Ripple Visualization Script (Time-Axis Aware)

- Loads softmax results from time-dependent classification
- Interpolates + smooths probabilities to image grid
- Applies contour and region filtering
- Saves one PNG per time frame
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from scipy.ndimage import rotate
from skimage.measure import label, regionprops
from scipy.signal import windows
import pickle
import cftime
import datetime

def get_timestamp(time_val):
    """Safely convert NetCDF time objects to readable string."""
    # NumPy datetime64
    if isinstance(time_val, np.datetime64):
        return np.datetime_as_string(time_val, unit="s")

    # CFTime (e.g., cftime.DatetimeNoLeap, cftime.DatetimeGregorian)
    elif isinstance(time_val, cftime.DatetimeNoLeap) or isinstance(time_val, cftime.DatetimeGregorian):
        return time_val.strftime("%Y-%m-%d %H:%M:%S")

    # Generic cftime type (covers multiple calendar variants)
    elif isinstance(time_val, cftime.datetime):
        return time_val.strftime("%Y-%m-%d %H:%M:%S")

    # Standard Python datetime
    elif isinstance(time_val, datetime.datetime):
        return time_val.strftime("%Y-%m-%d %H:%M:%S")

    # Numeric (e.g., seconds since some base time)
    elif np.issubdtype(type(time_val), np.number):
        return f"{float(time_val):.0f}s"

    # String fallback
    else:
        return str(time_val)



# ------------------------
# Hamming smoothing
# ------------------------
def smooth_hamm(softmax, mx, my, kx, ky, sx, sy):
    """
    Interpolate & smooth softmax maps from sliding windows
    """
    softmax = np.squeeze(softmax)
    jy, jx = softmax.shape
    x = (np.arange(jx) * sx) + (kx + 1) / 2
    y = (np.arange(jy) * sy) + (ky + 1) / 2

    # Interpolate along y-axis
    tmp = np.zeros((my, jx))
    for i in range(jx):
        tmp[:, i] = np.interp(np.arange(1, my + 1), y, softmax[:, i])

    # Interpolate along x-axis
    tmp1 = np.zeros((my, mx))
    for j in range(my):
        tmp1[j, :] = np.interp(np.arange(1, mx + 1), x, tmp[j, :])

    data = tmp1.copy()

    # --- Apply Hamming smoothing ---
    nx = int((kx - 1) / 4 + 1)
    ny = int((ky - 1) / 4 + 1)
    wx = windows.hamming(nx)
    wy = windows.hamming(ny)
    wx = wx / wx.sum()
    wy = wy / wy.sum()

    tmp2 = data.copy()
    for i in range(mx - nx + 1):
        tmp2[:, i + (nx - 1) // 2] = tmp1[:, i : i + nx] @ wx

    data = tmp2.copy()
    for j in range(my - ny + 1):
        data[j + (ny - 1) // 2, :] = wy @ tmp2[j : j + ny, :]

    return data


# ------------------------
# Config
# ------------------------
year = "2009"
ci = [0, 0.1, 0.8]
outdir = f"classified_plots_{year}"
os.makedirs(outdir, exist_ok=True)

# ------------------------
# Load softmax results
# ------------------------
pkl_file = f"softmax{year}.pkl"
with open(pkl_file, "rb") as f:
    results = pickle.load(f)

fnList = results["fnList"]
softmax_list = results["softmax"]
rippleLoc = results["rippleLoc"]
time_list = results["time"]
kx = results["kx"]
ky = results["ky"]
sx = results["sx"]
sy = results["sy"]

print(f"Loaded {len(fnList)} files from {pkl_file}")

# ------------------------
# Loop over files and time frames
# ------------------------
for m, fname in enumerate(fnList):
    ds = xr.open_dataset(fname, engine="netcdf4")
    intensity = ds["intensity_diff"].values  # (time, y, x)
    times = ds['time'].values
    my, mx = intensity.shape

    img = intensity[:, :]
    img = rotate(img, 90, reshape=False)

    # normalize (robust normalization)
    a = np.median(img)
    b = np.median(np.abs(img - a))
    imgN = 0.5 * (img - a) / (b * 4.0) + 0.5
    imgN = np.clip(imgN, 0, 1)

    # interpolate + smooth
    softmap = np.array(softmax_list[m], dtype=float)
    data = smooth_hamm(softmap, mx, my, kx, ky, sx, sy)

    # Plot
    plt.figure(figsize=(8, 6))
    plt.imshow(img, cmap="gray", origin="upper")
    plt.contour(data, ci, colors="w", linewidths=0.5)

    # yellow frame (data coverage)
    jx = (mx - kx) // sx + 1
    jy = (my - ky) // sy + 1
    x1 = 1 + (kx - 1) / 2 + 5
    x2 = (jx - 1) * sx + 1 + (kx - 1) / 2 - 5
    y1 = 1 + (ky - 1) / 2 + 7
    y2 = (jy - 1) * sy + 1 + (ky - 1) / 2 - 3
    plt.plot([x1, x2, x2, x1, x1],
            [my - y2, my - y2, my - y1, my - y1, my - y2],
            color="y", linewidth=0.5)

    # Region filtering
    BW = data > 0
    L = label(BW)
    stats = regionprops(L)
    keep = [s.label for s in stats if s.area > 250 and s.eccentricity < 0.95]
    BW2 = np.isin(L, keep)
    if np.any(BW2):
        plt.contour(BW2, levels=[0], colors="g", linewidths=2)

    BW = data > 0
    L = label(BW)
    stats = regionprops(L)
    if len(stats) > 0:
        plt.contour(BW, levels=[0], colors="r", linewidths=2)
    # (Optional) Plot true ripple locations if available
    if rippleLoc[m]:
        locs = np.array(rippleLoc[m])
        if locs.ndim == 1:
            x, y = locs
            x_rot = y
            y_rot = mx - x
            plt.plot(x_rot, y_rot, "ro", markersize=5)
        else:
            for (x, y) in locs:
                x_rot = y
                y_rot = mx - x
                plt.plot(x_rot, y_rot, "ro", markersize=5)
    plt.title(f"{os.path.basename(fname)}")
    plt.axis("equal")

    # Save figure
    outfile = os.path.join(outdir, f"{os.path.basename(fname).replace('.nc','')}_{m}.png")
    plt.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close()

print(f"Saved all plots to {outdir}")
