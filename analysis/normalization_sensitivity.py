#!/usr/bin/env python3
"""Create visual MAD-normalization comparisons and document ablation limits."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image
from scipy.ndimage import rotate

from revision_utils import DEFAULT_CONFIG, ROOT, load_config, save_figure, write_csv, write_text


def crop(image: np.ndarray, x: int, y: int, size: int = 41) -> np.ndarray:
    half = size // 2
    return image[max(0, y-half):y+half+1, max(0, x-half):x+half+1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--examples", type=int, default=4)
    args = parser.parse_args()
    config = load_config(args.config)
    candidates = sorted((ROOT / "cropped_ripples_mm_norm/ripple").glob("*rot000*.png"))[: args.examples]
    if len(candidates) < args.examples:
        candidates += sorted((ROOT / "cropped_ripples_mm_norm/none").glob("*rot000*.png"))[: args.examples - len(candidates)]
    fig, axes = plt.subplots(len(candidates), 3, figsize=(7.2, 1.9 * len(candidates)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    records = []
    pattern = re.compile(r"OH(\d{8})_diff_t(\d+)_x(\d+)_y(\d+)_rot(\d+)")
    for row, path in enumerate(candidates):
        match = pattern.search(path.name)
        if not match:
            continue
        date, time_index, x, y, angle = match.groups()
        year = date[:4]
        raw_path = ROOT / f"ALOASI_imager/Original_NC/{year}/OH{date}.nc"
        diff_path = ROOT / f"ALOASI_imager/Original_NC/{year}/OH{date}_diff.nc"
        with xr.open_dataset(raw_path) as raw_ds, xr.open_dataset(diff_path) as diff_ds:
            raw = np.asarray(raw_ds.intensity.isel(time=min(int(time_index) + 1, raw_ds.sizes["time"] - 1)).values)
            difference = np.asarray(diff_ds.intensity_diff.isel(time=int(time_index)).values)
        raw_patch = rotate(crop(raw, int(x), int(y)), int(angle), reshape=False, order=1, mode="reflect")
        difference_patch = rotate(crop(difference, int(x), int(y)), int(angle), reshape=False, order=1, mode="reflect")
        normalized = np.asarray(Image.open(path))
        for col, (image, title) in enumerate(((raw_patch, "Raw intensity"), (difference_patch, "Time difference"), (normalized, "MAD-normalized"))):
            lo, hi = np.nanpercentile(image, [1, 99])
            axes[row, col].imshow(image, cmap="gray", origin="lower", vmin=lo, vmax=hi)
            axes[row, col].set_title(title if row == 0 else "")
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(f"{date}\nt={time_index}", fontsize=7)
        records.append({"example_file": str(path.relative_to(ROOT)), "raw_file": str(raw_path.relative_to(ROOT)), "difference_file": str(diff_path.relative_to(ROOT)), "time_index": int(time_index), "x": int(x), "y": int(y), "rotation_deg": int(angle), "comparison_type": "visual_only"})
    save_figure(fig, "revision_outputs/figures/figS3_normalization_comparison_examples", config)
    write_csv(pd.DataFrame(records), "revision_outputs/metrics/normalization_sensitivity.csv")
    diagnostic = """# MAD-normalization sensitivity summary

The repository supports a valid visual comparison of raw intensity, time-differenced intensity, and the exact MAD-normalized 41×41 products used for selected patches; Figure S3 provides that comparison.

A quantitative preprocessing ablation is **not currently valid**. The supplied model was trained for MAD-normalized inputs, and no matched predictions or checkpoints exist for models trained consistently on raw-only or time-difference-only inputs. Applying the MAD-trained model directly to raw images would conflate distribution shift with preprocessing value. The visual examples can address whether structures become easier to see, but they cannot establish whether detection improvements arise from the CNN or normalization.

Required next step for causal comparison: define one leakage-free image-level split, train otherwise identical models for each preprocessing condition, and evaluate the same patch and event catalogs. No expensive retraining was launched.
"""
    write_text(diagnostic, "revision_outputs/diagnostics/normalization_sensitivity_summary.md")
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
