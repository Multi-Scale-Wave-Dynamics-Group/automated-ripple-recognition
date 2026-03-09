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

from nets.RippleCNN import RippleCNN  # or your chosen model
from nets.RippleSE import RippleSEModel
from nets.RippleAdvanced import AdvancedRippleNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Config ---
year = "2004"
base_dir = os.path.expanduser(f"/glade/campaign/univ/uerf0005/scratch/RRP/Nakamura_imager/{year}flat")
kx, ky = 41, 41
sx, sy = 5, 5
prob_threshold = 0.97   # ripple probability cutoff
patch_dir = f"cropped_ripples/{year}"
os.makedirs(patch_dir, exist_ok=True)

# --- Load trained model ---
#model = RippleCNN(num_classes=2).to(device)
#model.load_state_dict(torch.load("best_model_RippleCNN.pth", map_location=device))
model = RippleSEModel(num_classes=2).to(device)
model.load_state_dict(torch.load("/glade/campaign/univ/uerf0005/scratch/RRP/previous_weight/best_model_RippleSEModel.pth", map_location=device))
model.eval()
#model = AdvancedRippleNet(num_classes=2).to(device)
#model.load_state_dict(torch.load("/glade/campaign/univ/uerf0005/scratch/RRP/previous_weight/best_model_AdvancedRippleNet.pth", map_location=device))
#model.eval()

# --- Normalization (like MATLAB imgNorm) ---
def img_norm(img):
    a = np.median(img)
    b = np.median(np.abs(img - a))
    imgn = 0.5 * (img - a) / (b * 4.0) + 0.5
    return np.clip(imgn, 0, 1)

# --- Transform to match training preprocessing ---
to_tensor = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((41, 41)),
    transforms.ToTensor()
])

# --- Collect NetCDF files ---
ncfiles = sorted(glob.glob(f"{base_dir}/0*/**/*imagedata0.nc", recursive=True))
#ncfiles = sorted(glob.glob(f"{base_dir}/*.nc"))
print(f"Found {len(ncfiles)} files")

# --- Ripple list (labels) ---
ripple_list = np.loadtxt(f"ripple_locations{year}.dat")  # id, x, y
print(ripple_list)
fn_list, ripple_loc, softmax_list = [], [], []
patch_count = 0

# --- Sliding window classification ---
for fname in ncfiles:
    basename = os.path.basename(fname)
    file_id = int(basename[1:10])
    if file_id not in ripple_list[:, 0]:
        continue

    print(f"Processing {fname}")

    # Load and rotate image
    ds = xr.open_dataset(fname, engine="netcdf4")
    img = np.squeeze(ds["IMAGEDATA0"].values)
    img = rotate(img, 90, reshape=False)
    my, mx = img.shape
    imgN = img_norm(img)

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

            # --- Extract & save patches classified as ripple ---
            #if probs[1] >= prob_threshold:
            #    patch_fname = os.path.join(
            #        patch_dir,
            #        f"{file_id}_{ix:03d}_{iy:03d}_p{probs[1]:.2f}.png"
            #    )
            #    patch_img.save(patch_fname)
            #    patch_count += 1

    # Save results
    fn_list.append(fname)
    softmax_list.append(softmap)

    ids = ripple_list[:, 0] == file_id
    xy = ripple_list[ids, 1:3] if np.any(ids) else []
    ripple_loc.append(xy)

# --- Save metadata (softmax maps, filenames, ripple locs) ---
results = {
    "fnList": fn_list,
    "rippleLoc": ripple_loc,
    "softmax": np.array(softmax_list, dtype=object),
    "kx": kx,
    "ky": ky,
    "sx": sx,
    "sy": sy
}
with open(f"softmax{year}.pkl", "wb") as f:
    pickle.dump(results, f)

print(f"Saved results to softmax{year}.pkl")
