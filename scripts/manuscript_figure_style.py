"""Shared publication style for manuscript Figures 4--6."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


# Okabe--Ito colors already used by the revised manuscript.
REFERENCE_BLUE = "#0072B2"
AUTOMATED_ORANGE = "#E69F00"
OVERLAP_GREEN = "#009E73"
DIFFERENCE_BLACK = "#000000"
EDGE_COLOR = "#333333"
GRID_COLOR = "#D9D9D9"

FONT_FAMILY = "DejaVu Sans"
FIGURE_TITLE_SIZE = 14
PANEL_TITLE_SIZE = 12
AXIS_LABEL_SIZE = 11
TICK_LABEL_SIZE = 9.5
LEGEND_SIZE = 9
ANNOTATION_SIZE = 8.5

FIGURE_SIZE = (12.0, 7.2)
FIGURE_DPI = 600
TOTAL_GROUP_WIDTH = 0.78
BAR_EDGE_WIDTH = 0.6
AXIS_LINE_WIDTH = 0.8
GRID_LINE_WIDTH = 0.6
ZERO_LINE_WIDTH = 1.0


def configure_manuscript_style() -> None:
    """Apply the common typography and line settings for Figures 4--6."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT_FAMILY],
            "font.size": TICK_LABEL_SIZE,
            "figure.titlesize": FIGURE_TITLE_SIZE,
            "figure.titleweight": "bold",
            "axes.titlesize": PANEL_TITLE_SIZE,
            "axes.titleweight": "bold",
            "axes.labelsize": AXIS_LABEL_SIZE,
            "axes.linewidth": AXIS_LINE_WIDTH,
            "xtick.labelsize": TICK_LABEL_SIZE,
            "ytick.labelsize": TICK_LABEL_SIZE,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": AXIS_LINE_WIDTH,
            "ytick.major.width": AXIS_LINE_WIDTH,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "legend.fontsize": LEGEND_SIZE,
            "legend.frameon": False,
            "savefig.dpi": FIGURE_DPI,
            "savefig.transparent": False,
            "savefig.facecolor": "white",
        }
    )


def grouped_bar_width(number_series: int) -> float:
    """Return a consistent total visual width for grouped bars."""
    if number_series <= 0:
        raise ValueError("number_series must be positive")
    return TOTAL_GROUP_WIDTH / number_series


def style_axis(axis: plt.Axes, *, horizontal_grid: bool = True) -> None:
    """Apply common spines, ticks, and optional horizontal grid lines."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_linewidth(AXIS_LINE_WIDTH)
    axis.spines["bottom"].set_linewidth(AXIS_LINE_WIDTH)
    axis.tick_params(
        axis="both",
        which="major",
        direction="out",
        width=AXIS_LINE_WIDTH,
        length=3.5,
        labelsize=TICK_LABEL_SIZE,
    )
    if horizontal_grid:
        axis.grid(
            axis="y",
            color=GRID_COLOR,
            linewidth=GRID_LINE_WIDTH,
            alpha=0.8,
        )
        axis.set_axisbelow(True)


def bar_style() -> dict[str, object]:
    """Return the common edge treatment for manuscript bars."""
    return {"edgecolor": EDGE_COLOR, "linewidth": BAR_EDGE_WIDTH}


def legend_style(**overrides: object) -> dict[str, object]:
    """Return common compact, frameless legend settings."""
    settings: dict[str, object] = {
        "frameon": False,
        "fontsize": LEGEND_SIZE,
        "handlelength": 1.8,
        "handletextpad": 0.5,
        "labelspacing": 0.35,
        "borderaxespad": 0.25,
    }
    settings.update(overrides)
    return settings


def save_manuscript_figure(figure: plt.Figure, output: Path, stem: str) -> None:
    """Write matching 600-dpi PNG and vector PDF manuscript assets."""
    output.mkdir(parents=True, exist_ok=True)
    common = {
        "bbox_inches": "tight",
        "pad_inches": 0.04,
        "transparent": False,
        "facecolor": "white",
    }
    figure.savefig(output / f"{stem}.png", dpi=FIGURE_DPI, **common)
    figure.savefig(output / f"{stem}.pdf", **common)

