import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from skimage import restoration
from skimage.util import img_as_float
import cv2

# ---------------------------
# Normalization (keep your logic)
# ---------------------------
def robust_norm(img):
    a = np.nanmedian(img)
    b = np.nanmedian(np.abs(img - a)) + 1e-6
    x = 0.5 * (img - a) / (4*b) + 0.5
    return np.clip(x, 0, 1)


# ---------------------------
# Denoising Methods
# ---------------------------
def gaussian_denoise(img, sigma=1.5):
    return gaussian_filter(img, sigma=sigma)

def anisotropic_diffusion(img, niter=12, kappa=40, gamma=0.15):
    """Perona–Malik anisotropic diffusion (edge-preserving)."""
    img = img.astype(np.float32)
    for _ in range(niter):
        nablaN = np.roll(img, -1, axis=0) - img
        nablaS = np.roll(img,  1, axis=0) - img
        nablaE = np.roll(img, -1, axis=1) - img
        nablaW = np.roll(img,  1, axis=1) - img
        cN = np.exp(-(nablaN/kappa)**2)
        cS = np.exp(-(nablaS/kappa)**2)
        cE = np.exp(-(nablaE/kappa)**2)
        cW = np.exp(-(nablaW/kappa)**2)
        img += gamma * (cN*nablaN + cS*nablaS + cE*nablaE + cW*nablaW)
    return img

def tv_denoise(img, weight=0.08):
    """Total-Variation minimization (ROF model)."""
    return restoration.denoise_tv_chambolle(img, weight=weight)

def nl_means_denoise(img, h=0.8, patch_size=7, patch_distance=11):
    """Non-Local Means denoiser (robust for fine ripples)."""
    sigma_est = np.mean(restoration.estimate_sigma(img, channel_axis=None))
    return restoration.denoise_nl_means(
        img, h=h*sigma_est,
        patch_size=patch_size,
        patch_distance=patch_distance,
        fast_mode=True
    )

def wavelet_denoise(img):
    """Translation-invariant soft threshold wavelet."""
    return restoration.denoise_wavelet(img, rescale_sigma=True)

def bilateral_denoise(img, sigma_color=0.06, sigma_spatial=2.5):
    """Yaroslavsky/SUSAN-style bilateral smoothing."""
    img8 = (robust_norm(img)*255).astype(np.uint8)
    out = cv2.bilateralFilter(img8, d=0,
                              sigmaColor=sigma_color*255,
                              sigmaSpace=sigma_spatial)
    return out.astype(np.float32)/255.0


# ---------------------------
# Apply to your imager frame
# ---------------------------
fname = '/glade/campaign/univ/uerf0005/scratch/RRP/ALOASI_data/Original_NC/2024/OH20240508.nc'
ds = xr.open_dataset(fname, engine="netcdf4")
A = ds['intensity']
D = A.diff(dim='time')

frame = 110
img = D.isel(time=frame).values
img_n = robust_norm(img)

methods = {
    "Gaussian": gaussian_denoise(img_n),
    "Anisotropic": anisotropic_diffusion(img_n),
    "Total Variation": tv_denoise(img_n),
    #"NL-Means": nl_means_denoise(img_n),
    #"Wavelet": wavelet_denoise(img_n),
    #"Bilateral": bilateral_denoise(img_n)
}

# ---------------------------
# Visualization
# ---------------------------
plt.figure(figsize=(14, 8))
plt.subplot(1, 4, 1)
plt.imshow(img_n.T, cmap='gray', origin='upper')
plt.title("Raw Δ frame")
plt.axis("off")

for i, (name, den) in enumerate(methods.items(), start=2):
    plt.subplot(1, 4, i)
    plt.imshow(robust_norm(den).T, cmap='gray', origin='upper')
    plt.title(name)
    plt.axis("off")

plt.tight_layout()
plt.show()
