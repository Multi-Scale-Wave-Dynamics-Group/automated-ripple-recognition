import os
import cv2
import numpy as np
from pathlib import Path

def generate_ripple_image(size=41, n_ripples=3, angle=0, noise_level=0.1):
    y, x = np.indices((size, size))
    theta = np.deg2rad(angle)
    x_rot = x*np.cos(theta) - y*np.sin(theta)

    img = np.zeros((size, size))
    for i in range(n_ripples):
        wavelength = np.random.randint(6, 15)
        phase = np.random.rand() * 2*np.pi
        # small curvature
        x_warp = x_rot + 3*np.sin(0.1*y + np.random.rand()*5)
        # local wavelength variation
        wavelength_map = wavelength + 2*np.sin(0.05*y)
        # amplitude modulation
        amp_mod = 0.7 + 0.3*np.sin(0.05*x + np.random.rand()*10)
        img += amp_mod * np.sin(2*np.pi*x_warp / wavelength_map + phase)

    # normalize 0–1
    img = (img - img.min()) / (img.max() - img.min())
    # smooth noise
    noise = cv2.GaussianBlur(np.random.randn(size, size), (3,3), 0)
    img += noise_level * noise
    return np.clip(img, 0, 1)

out_dir = Path("syntheticRippleData/ripple")  # put inside ImageFolder structure
out_dir.mkdir(parents=True, exist_ok=True)

for i in range(1000):  # generate 1000 patches
    ripple_img = generate_ripple_image(size=41,
                                       n_ripples=np.random.randint(2,5),
                                       angle=np.random.randint(0,180),
                                       noise_level=0.15)
    img_uint8 = (ripple_img * 255).astype("uint8")
    cv2.imwrite(str(out_dir / f"ripple_{i:04d}.png"), img_uint8)

    