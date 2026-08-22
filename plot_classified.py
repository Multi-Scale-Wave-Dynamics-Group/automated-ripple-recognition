import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from scipy.ndimage import rotate
from skimage.measure import label, regionprops
import pickle
import os
import numpy as np
from scipy.signal import windows

def smooth_hamm(softmax, mx, my, kx, ky, sx, sy):
    """
    Python version of smoothHamm.m
    - softmax: (jy, jx) probability map from sliding windows
    - mx, my: original image dimensions
    - kx, ky: window size
    - sx, sy: strides
    Returns:
        data (my, mx): interpolated + smoothed probability map
    """
    jy, jx = softmax.shape

    # centers of sliding windows
    x = (np.arange(jx) * sx) + (kx + 1) / 2
    y = (np.arange(jy) * sy) + (ky + 1) / 2

    # 1D interpolation along y-axis
    tmp = np.zeros((my, jx))
    for i in range(jx):
        tmp[:, i] = np.interp(np.arange(1, my+1), y, softmax[:, i])

    # 1D interpolation along x-axis
    tmp1 = np.zeros((my, mx))
    for j in range(my):
        tmp1[j, :] = np.interp(np.arange(1, mx+1), x, tmp[j, :])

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
        tmp2[:, i + (nx - 1) // 2] = tmp1[:, i:i+nx] @ wx

    data = tmp2.copy()
    for j in range(my - ny + 1):
        data[j + (ny - 1) // 2, :] = wy @ tmp2[j:j+ny, :]

    return data

# --- Config ---
year = "2003"
kx, ky = 41, 41
sx, sy = 5, 5
ci = [0.5, 0.8, 0.99]
outdir = "classified_plots"
os.makedirs(outdir, exist_ok=True)
# --- Load softmax results (from classification step) ---
with open(f"softmax{year}.pkl", "rb") as f:
    results = pickle.load(f)

fnList = results["fnList"]
rippleLoc = results["rippleLoc"]
softmax_list = results["softmax"]

nf = len(rippleLoc)
print(f"Loaded {nf} files")

# --- Initialize tracer trajectory storage ---
tracer_traj = []

# --- Loop through images ---
for m, fname in enumerate(fnList):
    print(fname)
    ds = xr.open_dataset(fname, engine="netcdf4")
    img = np.squeeze(ds["IMAGEDATA0"].values)
    img = rotate(img, 90, reshape=False)
    my, mx = img.shape

    # normalize (MATLAB imgNorm)
    a = np.median(img)
    b = np.median(np.abs(img - a))
    imgN = 0.5 * (img - a) / (b * 4.0) + 0.5
    imgN = np.clip(imgN, 0, 1)

    # interpolate + smooth
    softmap = np.array(softmax_list[m], dtype=float)
    data = smooth_hamm(softmap, mx, my, kx, ky, sx, sy)
    
    plt.figure(figsize=(8,6))
    plt.imshow(imgN, cmap="gray", origin="upper")
    CS = plt.contour(data, ci, colors="w", linewidths=0.5)

    # yellow frame (data coverage)
    jx = (mx - kx) // sx + 1
    jy = (my - ky) // sy + 1
    x1 = 1 + (kx-1)/2 + 5
    x2 = (jx-1)*sx + 1 + (kx-1)/2 - 5
    y1 = 1 + (ky-1)/2 + 7
    y2 = (jy-1)*sy + 1 + (ky-1)/2 - 3
    plt.plot([x1,x2,x2,x1,x1], [my-y2,my-y2,my-y1,my-y1,my-y2],
             color="y", linewidth=0.5)

    # --- Region filtering (Area/Eccentricity) ---
    BW = data > 0.8
    L = label(BW)
    stats = regionprops(L)
    keep = [s.label for s in stats if s.area > 250 and s.eccentricity < 0.95]
    BW2 = np.isin(L, keep)
    if np.any(BW2):
        plt.contour(BW2, levels=[0.5], colors="g", linewidths=2)

    # --- Tracer peaks (max prob points) ---
    BW = data > 0.99
    L = label(BW)
    stats = regionprops(L)
    tracer_points = []  # always define
    if len(stats) > 0:
        plt.contour(BW, levels=[0.5], colors="r", linewidths=2)
        for region in stats:
            coords = region.coords
            region_vals = data[coords[:,0], coords[:,1]]
            max_idx = np.argmax(region_vals)
            peak_y, peak_x = coords[max_idx]
            tracer_points.append((peak_x, peak_y))
            plt.plot(peak_x, peak_y, "c*", markersize=6, label="Tracer Peak")
    tracer_traj.append(tracer_points)

    # --- True ripple location (for reference) ---
    locs = np.array(rippleLoc[m])
    if locs.ndim == 1:
        x, y = locs
        x_rot = my - y
        y_rot = mx - x
        plt.plot(x_rot, y_rot, "ro", markersize=5, label="True Ripple")
    else:
        for (x, y) in locs:
            x_rot = my- y
            y_rot = mx - x
            plt.plot(x_rot, y_rot, "ro", markersize=5)
    plt.title(os.path.basename(fname))
    plt.axis("equal")

    outfile = os.path.join(outdir, os.path.basename(fname).replace(".nc", ".png"))
    plt.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close()
    ds.close()

# --- Save tracer trajectory ---
with open(f"tracer_traj_{year}.pkl", "wb") as f:
    pickle.dump({"fnList": fnList, "tracer_traj": tracer_traj}, f)
