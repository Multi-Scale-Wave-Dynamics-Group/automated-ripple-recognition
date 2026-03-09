import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import os

def img_norm(img):
    """Normalize image to [0,1] based on median absolute deviation."""
    a = np.median(img)
    b = np.median(np.abs(img - a))
    imgn = 0.5 * (img - a) / (b * 4.0) + 0.5
    return np.clip(imgn, 0, 1)

# ------------------------------
# Config
# ------------------------------
fname = "/glade/campaign/univ/uerf0005/scratch/RRP/ALOASI_data/Original_NC/2024/OH20240508.nc" # "/glade/campaign/univ/uerf0005/scratch/RRP/ALOASI_data/OH20240430CiSr(v4).nc"
var =  "intensity"  #"RmvInterpCropImageArr"  or "intensity"
#fname = "/glade/campaign/univ/uerf0005/scratch/RRP/ALOASI_data/OH20240430CiSr(v4).nc";
#var = "RmvInterpCropImageArr"
outdir = "/glade/campaign/univ/uerf0005/scratch/RRP/ALOASI_data/diff_frames_orig"
os.makedirs(outdir, exist_ok=True)

# ------------------------------
# Load dataset
# ------------------------------
ds = xr.open_dataset(fname, engine="netcdf4")
A = ds[var]  # shape: (time, lon, lat)
nt = A.sizes["time"]

# ------------------------------
# Compute frame-to-frame differences
# ------------------------------
D = A.diff(dim="time")  # shape: (time-1, lon, lat)

# ------------------------------
# Loop through all frames
# ------------------------------
for i in range(D.sizes["time"]):
    diff_frame = D.isel(time=i).values

    # normalize and plot
    norm_img = img_norm(diff_frame)

    plt.figure(figsize=(7, 6))
    plt.imshow(norm_img.T, cmap="gray", origin="upper")
    plt.title(f"Δ frame {i} → {i+1}")
    plt.xlabel("lon index")
    plt.ylabel("lat index")

    vmax = np.nanpercentile(np.abs(diff_frame), 99)
    plt.colorbar(label=f"Δ {var} (vmax={vmax:.2f})")

    plt.tight_layout()
    outpath = os.path.join(outdir, f"diff_{i:03d}_{i+1:03d}.png")
    plt.savefig(outpath, dpi=200)
    plt.close()

    print(f"Saved {outpath}")

print(f"✅ Done! Generated {D.sizes['time']} difference frames in {outdir}")
