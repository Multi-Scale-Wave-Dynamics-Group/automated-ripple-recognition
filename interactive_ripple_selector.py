import os
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from scipy.ndimage import rotate  # ✅ for rotation augmentation
import sys

# -----------------------------
# CONFIGURATION
# -----------------------------
base_dir =  "/glade/campaign/univ/uerf0005/scratch/RRP/ALOASI_imager/Original_NC/2009/diff_nc_frame"
save_dir = "cropped_ripples"
varname =  "intensity_diff"
window_size = 41
rotation_step = 10
os.makedirs(save_dir, exist_ok=True)

# create subfolders
for lbl in ["ripple", "none"]:
    os.makedirs(os.path.join(save_dir, lbl), exist_ok=True)

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def img_norm(img):
    """Robust normalization using median and MAD."""
    a = np.median(img)
    b = np.median(np.abs(img - a))
    imgn = 0.5 * (img - a) / (b * 4.0) + 0.5
    return np.clip(imgn, 0, 1)

def crop_window(x, y, size, img):
    """Crop a square window centered at (x,y)."""
    half = size // 2
    y_min, y_max = max(y - half, 0), min(y + half + 1, img.shape[0])
    x_min, x_max = max(x - half, 0), min(x + half + 1, img.shape[1])
    return img[y_min:y_max, x_min:x_max]

def save_patch(patch, filename_prefix, x, y, t_idx, nc_filename, label):
    """Save cropped patch + augmentations to label folder."""
    coord_path = os.path.join(save_dir, "ripple_coords.txt")
    label_dir = os.path.join(save_dir, label)
    os.makedirs(label_dir, exist_ok=True)

    # Convert [0,1] to [0,255]
    patch_uint8 = (patch * 255).astype(np.uint8)

    for angle in range(0, 360, rotation_step):
        patch_rot = rotate(patch_uint8, angle, reshape=False, order=1, mode='reflect')
        patch_path = os.path.join(
            label_dir,
            f"{filename_prefix}_t{t_idx:03d}_x{x}_y{y}_rot{angle:03d}_{label}.png"
        )
        imageio.imwrite(patch_path, patch_rot)
        # Log: file, t, x, y, angle, label, path
        with open(coord_path, "a") as f:
            f.write(f"{nc_filename},{t_idx},{x},{y},{angle},{label},{patch_path}\n")

    print(f"✅ Saved patch ({x},{y}) t={t_idx} as {label} with rotations 0–{360-rotation_step}°")

# -----------------------------
# MAIN CLASS
# -----------------------------
class RipplePicker:
    """Interactive picker with ripple/none label flags."""
    def __init__(self, files):
        self.files = files
        self.file_idx = 0
        self.t_idx = 0
        self.current_label = "ripple"  # default label
        self.load_current_dataset()

        # Interactive figure
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.cid_click = self.fig.canvas.mpl_connect('button_press_event', self.onclick)
        self.cid_key = self.fig.canvas.mpl_connect('key_press_event', self.onkey)
        self.update_image()

    def load_current_dataset(self):
        path = self.files[self.file_idx]
        self.ds = xr.open_dataset(path)
        if varname not in self.ds:
            var_guess = list(self.ds.data_vars.keys())[0]
            print(f"⚠️ Variable '{varname}' not found, using '{var_guess}' instead.")
            self.var = var_guess
        else:
            self.var = varname
        self.data = self.ds[self.var].values
        if self.data.ndim == 2:
            self.data = self.data[None, ...]
        self.nt = self.data.shape[0]
        self.current_file = os.path.basename(path)
        print(f"📄 Loaded {self.current_file} with {self.nt} time steps.")

    def update_image(self):
        img = img_norm(self.data[self.t_idx, :, :])
        self.normed_img = img
        self.ax.clear()
        self.ax.imshow(img, cmap="gray", origin="lower")
        self.ax.set_title(
            f"[File {self.file_idx+1}/{len(self.files)}] {self.current_file}\n"
            f"Time {self.t_idx+1}/{self.nt} | Label: {self.current_label.upper()} | "
            f"Click to crop {window_size}×{window_size} | "
            f"r=Ripple, n=None | ←/→ file | ↑/↓ time | q quit"
        )
        self.fig.canvas.draw_idle()

    def onclick(self, event):
        if event.xdata is None or event.ydata is None:
            return
        x, y = int(event.xdata), int(event.ydata)
        patch = crop_window(x, y, window_size, self.normed_img)
        prefix = os.path.splitext(self.current_file)[0]
        save_patch(patch, prefix, x, y, self.t_idx, self.current_file, self.current_label)

    def onkey(self, event):
        """Keyboard navigation and labeling."""
        if event.key in ['r']:
            self.current_label = "ripple"
            print("🔵 Label set to RIPPLE")
            self.update_image()
        elif event.key in ['n']:
            self.current_label = "none"
            print("⚪ Label set to NONE")
            self.update_image()
        elif event.key in ['right', 'd']:
            self.file_idx = (self.file_idx + 1) % len(self.files)
            self.t_idx = 0
            self.ds.close()
            self.load_current_dataset()
            self.update_image()
        elif event.key in ['left', 'a']:
            self.file_idx = (self.file_idx - 1) % len(self.files)
            self.t_idx = 0
            self.ds.close()
            self.load_current_dataset()
            self.update_image()
        elif event.key in ['up', 'w']:
            self.t_idx = (self.t_idx + 1) % self.nt
            self.update_image()
        elif event.key in ['down', 's']:
            self.t_idx = (self.t_idx - 1) % self.nt
            self.update_image()
        elif event.key == 'q':
            self.ds.close()
            plt.close(self.fig)
            print("👋 Exiting interactive picker")

# -----------------------------
# RUN INTERFACE
# -----------------------------
def run_patch_picker():
    """Run the original patch-cropping interface."""
    nc_files = sorted(
        glob.glob(os.path.join(base_dir, "*.hdf5")) +
        glob.glob(os.path.join(base_dir, "*.nc"))
    )
    if not nc_files:
        raise FileNotFoundError(f"No NetCDF or HDF5 files found in {base_dir}")
    print(f"📂 Found {len(nc_files)} files")

    picker = RipplePicker(nc_files)
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "audit":
        from ripple_audit.manual_review import run_audit_cli

        run_audit_cli(sys.argv[2:])
    else:
        run_patch_picker()
