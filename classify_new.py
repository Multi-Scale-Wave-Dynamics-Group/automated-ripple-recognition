"""
Ripple Classification Script (with time axis support, no predefined ripple locations)
"""

import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr
from scipy.ndimage import rotate
from torchvision import transforms
from PIL import Image
import pickle
from nets.RippleSE import RippleSEModel  # or RippleCNN / AdvancedRippleNet

# ------------------------
# Device
# ------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------
# Config
# ------------------------
year = "2010"
base_dir = os.path.expanduser(
    f"/glade/campaign/univ/uerf0005/scratch/RRP/ALOASI_imager/test/2010/"
)
kx, ky = 41, 41
sx, sy = 5, 5
prob_threshold = 0.97  # ripple probability cutoff
patch_dir = f"cropped_ripples/{year}"
os.makedirs(patch_dir, exist_ok=True)

# ------------------------
# Load trained model
# ------------------------
model = RippleSEModel(num_classes=2).to(device)
model.load_state_dict(torch.load("best_RippleSEModel.pth", map_location=device))
model.eval()

# ------------------------
# Normalization
# ------------------------
def img_norm(img):
    a = np.median(img)
    b = np.median(np.abs(img - a))
    imgn = 0.5 * (img - a) / (b * 4.0) + 0.5
    return np.clip(imgn, 0, 1)

# ------------------------
# Transform to match training preprocessing
# ------------------------
to_tensor = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((41, 41)),
    transforms.ToTensor()
])

# ------------------------
# Collect NetCDF files
# ------------------------
nc_files = sorted(glob.glob(f"{base_dir}/*OH*.nc"))
print(f"Found {len(nc_files)} files")

# ------------------------
# Sliding window classification (per time frame)
# ------------------------
fn_list, ripple_loc, softmax_list, time_list = [], [], [], []

for fname in nc_files:
    print(f"Processing {fname}")
    ds = xr.open_dataset(fname, engine="netcdf4")

    # Variables
    intensity = ds["intensity_diff"].values  # shape (time, y, x)
    times = ds["time"].values           # shape (time,)
    my, mx = intensity.shape
    print(f"File shape: y={my}, x={mx}")

    file_softmaps = []

    # Loop through time frames
    
    img = intensity[:, :]
    img = rotate(img, 90, reshape=False)
    imgN = img_norm(img)

    # Patch grid
    jx = (mx - kx) // sx + 1
    jy = (my - ky) // sy + 1
    softmap = np.zeros((jy, jx))

    # Slide windows
    for ix in range(jx):
        i1 = ix * sx
        i2 = i1 + kx
        for iy in range(jy):
            j1 = iy * sy
            j2 = j1 + ky
            patch = imgN[j1:j2, i1:i2]
            patch = (patch * 255).astype(np.uint8)
            patch_img = Image.fromarray(patch)

            x = to_tensor(patch_img).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(x)
                probs = F.softmax(logits, dim=1).cpu().numpy().squeeze()
            softmap[iy, ix] = probs[1]  # ripple probability

    file_softmaps.append(softmap)

    # Save results for this file
    fn_list.append(fname)
    softmax_list.append(file_softmaps)   # list of [ntime, jy, jx]
    time_list.append(times)              # store corresponding times
    ripple_loc.append([])                # empty placeholder (no predefined locations)

# ------------------------
# Save metadata (softmax maps, filenames, times, ripple locs)
# ------------------------
results = {
    "fnList": fn_list,
    "rippleLoc": ripple_loc,       # empty lists for each file
    "softmax": np.array(softmax_list, dtype=object),  # list of lists
    "time": np.array(time_list, dtype=object),        # store time arrays
    "kx": kx,
    "ky": ky,
    "sx": sx,
    "sy": sy
}
out_file = f"softmax{year}.pkl"
with open(out_file, "wb") as f:
    pickle.dump(results, f)

print(f"Saved results to {out_file}")
