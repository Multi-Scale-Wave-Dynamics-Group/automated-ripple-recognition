#!/usr/bin/env python3
"""Generate revised detection examples from saved score maps and source images."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import rotate
from skimage.measure import label, regionprops

from revision_utils import DEFAULT_CONFIG, ROOT, load_config, save_figure, write_text
from threshold_sensitivity import smooth_hamm

MANUSCRIPT_TEXT_SIZE = 18
MANUSCRIPT_TITLE_SIZE = 20
SEARCH_RADIUS_PIXELS = 125
SEARCH_RADIUS_LINEWIDTH = 2.0
MODEL_CONTOUR_LINEWIDTH = 2.0
MODEL_CONTOUR_HALO_LINEWIDTH = 3.5
SE_CNN_STAR_SIZE = 100
MANUAL_STAR_SIZE = 160
SE_CNN_LEGEND_STAR_SIZE = 12
MANUAL_LEGEND_STAR_SIZE = 16


def _manuscript_font_family() -> str:
    """Use Times New Roman, or the system's metrically equivalent Times face."""
    for family in ("Times New Roman", "Times"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        return family
    return "STIXGeneral"


def mad_normalize(image: np.ndarray) -> np.ndarray:
    median = np.nanmedian(image)
    mad = np.nanmedian(np.abs(image - median))
    return np.clip(0.5 * (image - median) / (4 * mad) + 0.5, 0, 1) if mad > 0 else np.zeros_like(image, dtype=float)


def load_index() -> dict[str, dict]:
    index: dict[str, dict] = {}
    for year in (2003, 2004):
        with (ROOT / f"softmax{year}.pkl").open("rb") as stream:
            stored = pickle.load(stream)
        for filename, score, manual in zip(stored["fnList"], stored["softmax"], stored["rippleLoc"], strict=True):
            index[Path(filename).name] = {"path": Path(filename), "score": np.asarray(score, float), "manual": manual, **{name: int(stored[name]) for name in ("kx", "ky", "sx", "sy")}}
    return index


def _panels(
    filenames: list[str],
    config: dict,
    stem: str,
    title_prefix: str,
    *,
    show_title: bool = True,
    search_radius_pixels: int = 150,
    search_radius_linewidth: float = 0.8,
    model_contour_linewidth: float = 1.0,
    model_contour_halo_linewidth: float = 2.0,
    se_cnn_star_size: float = 38,
    manual_star_size: float = 38,
    se_cnn_legend_star_size: float = 6,
    manual_legend_star_size: float = 6,
) -> None:
    plt.rcParams.update({
        "font.family": _manuscript_font_family(),
        "font.size": MANUSCRIPT_TEXT_SIZE,
        "axes.labelsize": MANUSCRIPT_TEXT_SIZE,
        "axes.titlesize": MANUSCRIPT_TEXT_SIZE,
        "legend.fontsize": MANUSCRIPT_TEXT_SIZE,
        "xtick.labelsize": MANUSCRIPT_TEXT_SIZE,
        "ytick.labelsize": MANUSCRIPT_TEXT_SIZE,
        "mathtext.fontset": "stix",
    })
    index = load_index()
    manual = pd.read_csv(ROOT / "revision_outputs/source_data/standardized_manual_detections.csv")
    fig, axes = plt.subplots(len(filenames), 3, figsize=(14.4, 4.4 * len(filenames)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for row, filename in enumerate(filenames):
        stored = index[filename]
        with xr.open_dataset(stored["path"]) as dataset:
            raw = np.squeeze(dataset["IMAGEDATA0"].values)
        raw = rotate(raw, 90, reshape=False)
        normalized = mad_normalize(raw)
        my, mx = raw.shape
        probability = smooth_hamm(stored["score"], mx, my, stored["kx"], stored["ky"], stored["sx"], stored["sy"])
        lo, hi = np.nanpercentile(raw, [1, 99])
        axes[row, 0].imshow(raw, cmap="gray", origin="lower", vmin=lo, vmax=hi)
        axes[row, 1].imshow(normalized, cmap="gray", origin="lower", vmin=0, vmax=1)
        axes[row, 2].imshow(normalized, cmap="gray", origin="lower", vmin=0, vmax=1)
        if np.nanmin(probability) <= 0.99 <= np.nanmax(probability):
            # A white halo separates the blue contour from both bright and dark
            # image structure while preserving the requested heavier outline.
            axes[row, 2].contour(
                probability,
                levels=[0.99],
                colors=["white"],
                linewidths=model_contour_halo_linewidth,
            )
            axes[row, 2].contour(
                probability,
                levels=[0.99],
                colors=[config["figures"]["color_model"]],
                linewidths=model_contour_linewidth,
            )
        human_rows = manual[manual.filename == filename]
        # Manual x coordinates use the opposite horizontal convention from the
        # rotated image and score map displayed above.
        human_x = mx - human_rows.centroid_x
        axes[row, 2].add_patch(
            plt.Circle(
                ((mx - 1) / 2, (my - 1) / 2),
                radius=search_radius_pixels,
                fill=False,
                edgecolor="#FFFF00",
                linewidth=search_radius_linewidth,
                linestyle=(0, (4, 3)),
                alpha=0.9,
                zorder=3,
            )
        )
        axes[row, 2].scatter(
            human_x,
            human_rows.centroid_y,
            s=manual_star_size,
            color="#FFFF00",
            edgecolors="#6B6200",
            linewidths=0.8,
            marker="*",
            label="Manual",
            zorder=4,
        )
        # Put one star at the score-weighted centroid of every distinct region
        # enclosed by the 0.99 catalog contour.
        catalog_regions = regionprops(label(probability > 0.99), intensity_image=probability)
        catalog_x = [region.weighted_centroid[1] for region in catalog_regions]
        catalog_y = [region.weighted_centroid[0] for region in catalog_regions]
        axes[row, 2].scatter(
            catalog_x,
            catalog_y,
            s=se_cnn_star_size,
            color=config["figures"]["color_model"],
            marker="*",
            label="SE-CNN region",
            zorder=4,
        )
        axes[row, 2].set_xlim(-0.5, mx - 0.5)
        axes[row, 2].set_ylim(-0.5, my - 0.5)
        axes[row, 0].set_ylabel(Path(filename).stem[:12])
        for col in range(3):
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
    for ax, title in zip(axes[0], ("Raw image", "MAD-normalized image", "Score contours and catalogs"), strict=True): ax.set_title(title)
    handles = [
        plt.Line2D([0], [0], color=config["figures"]["color_model"], lw=model_contour_linewidth, label="score 0.99"),
        plt.Line2D([0], [0], marker="*", markersize=se_cnn_legend_star_size, color=config["figures"]["color_model"], linestyle="none", label="SE-CNN region"),
        plt.Line2D([0], [0], marker="*", markersize=manual_legend_star_size, color="#FFFF00", markeredgecolor="#6B6200", markeredgewidth=0.8, linestyle="none", label="Manual"),
        plt.Line2D([0], [0], color="#FFFF00", lw=search_radius_linewidth, linestyle=(0, (4, 3)), label=f"centered {search_radius_pixels}-pixel radius"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    if show_title:
        fig.suptitle(title_prefix, fontsize=MANUSCRIPT_TITLE_SIZE)
    save_figure(fig, stem, config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--examples", type=int, default=4)
    args = parser.parse_args()
    config = load_config(args.config)
    available = load_index()
    model_only = pd.read_csv(ROOT / "revision_outputs/metrics/model_only_events.csv").sort_values("score", ascending=False)
    selected = []
    for filename in model_only.filename.dropna().astype(str):
        if filename in available and filename not in selected:
            selected.append(filename)
        if len(selected) == args.examples:
            break
    if selected:
        _panels(selected, config, "revision_outputs/figures/figS1_model_only_detection_examples", "High-score model-only examples under the provisional event match")
    manuscript_examples = [
        name
        for name in (
            "031219050800oh_imagedata0.nc",
            "030925051600oh_imagedata0.nc",
            "040925093401oh_imagedata0.nc",
            "040925093800oh_imagedata0.nc",
        )
        if name in available
    ]
    if manuscript_examples:
        _panels(
            manuscript_examples,
            config,
            "revision_outputs/figures/fig3_detection_example_revised",
            "Selected SE-CNN Detection Examples",
            search_radius_pixels=SEARCH_RADIUS_PIXELS,
            search_radius_linewidth=SEARCH_RADIUS_LINEWIDTH,
            model_contour_linewidth=MODEL_CONTOUR_LINEWIDTH,
            model_contour_halo_linewidth=MODEL_CONTOUR_HALO_LINEWIDTH,
            se_cnn_star_size=SE_CNN_STAR_SIZE,
            manual_star_size=MANUAL_STAR_SIZE,
            se_cnn_legend_star_size=SE_CNN_LEGEND_STAR_SIZE,
            manual_legend_star_size=MANUAL_LEGEND_STAR_SIZE,
        )
    write_text(
        "# Detection-example provenance\n\nThe model-only examples are selected by descending saved region score from `model_only_events.csv`. “Model-only” depends on the provisional event matcher and is not equivalent to a confirmed false positive. The Nakamura products used by the saved inference code are raw `IMAGEDATA0` frames followed by MAD normalization; no matched time-differenced Nakamura product was found for these examples. Contour values are model-score thresholds, not calibrated probabilities.",
        "revision_outputs/diagnostics/example_detection_provenance.md",
    )
    print("selected", selected)


if __name__ == "__main__":
    main()
