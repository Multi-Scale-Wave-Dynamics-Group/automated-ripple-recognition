#!/usr/bin/env python3
"""Compare manual and model event counts by observing date."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

try:
    from .manuscript_figure_style import (
        AUTOMATED_ORANGE,
        DIFFERENCE_BLACK,
        FIGURE_SIZE,
        REFERENCE_BLUE,
        TOTAL_GROUP_WIDTH,
        ZERO_LINE_WIDTH,
        bar_style,
        configure_manuscript_style,
        grouped_bar_width,
        legend_style,
        save_manuscript_figure,
        style_axis,
    )
except ImportError:  # Direct execution: python scripts/plot_daily_event_count_comparison.py
    from manuscript_figure_style import (
        AUTOMATED_ORANGE,
        DIFFERENCE_BLACK,
        FIGURE_SIZE,
        REFERENCE_BLUE,
        TOTAL_GROUP_WIDTH,
        ZERO_LINE_WIDTH,
        bar_style,
        configure_manuscript_style,
        grouped_bar_width,
        legend_style,
        save_manuscript_figure,
        style_axis,
    )


FIGURE_CAPTION = (
    "Daily counts of provisionally linked reference and automated tracks in the "
    "selected manually positive validation cohort. The lower panel shows the "
    "automated-minus-reference count for each represented observing date. Counts "
    "are descriptive outputs of the provisional temporal-linking procedure and "
    "are not exposure-normalized archive-wide occurrence rates."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual-events", type=Path, required=True)
    parser.add_argument("--model-events", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roi-radius", type=float, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    return parser.parse_args()


def dated_counts(path: Path, label: str) -> pd.Series:
    events = pd.read_csv(path)
    dates = pd.to_datetime(events["start_time"], errors="raise").dt.date
    return dates.value_counts().sort_index().rename(label)


def main() -> None:
    args = parse_args()
    configure_manuscript_style()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    manual = dated_counts(args.manual_events, "manual_events")
    model = dated_counts(args.model_events, "model_events")
    daily = pd.concat([manual, model], axis=1).fillna(0).astype(int).sort_index()
    daily.index = pd.to_datetime(daily.index)
    daily.index.name = "date"
    daily["model_minus_manual"] = daily["model_events"] - daily["manual_events"]
    daily["absolute_difference"] = daily["model_minus_manual"].abs()
    daily.reset_index().to_csv(output / "daily_event_counts.csv", index=False)

    r, p = pearsonr(
        daily["manual_events"].to_numpy(dtype=float),
        daily["model_events"].to_numpy(dtype=float),
    )
    summary = {
        "scope": "union of dates represented in the manual or model event catalogs",
        "number_observing_dates": int(len(daily)),
        "manual_events": int(daily["manual_events"].sum()),
        "model_events": int(daily["model_events"].sum()),
        "model_minus_manual_events": int(daily["model_minus_manual"].sum()),
        "roi_radius_pixels": float(args.roi_radius),
        "model_score_rule": f"score > {args.threshold:g}",
        "mean_manual_events_per_observing_date": float(daily["manual_events"].mean()),
        "mean_model_events_per_observing_date": float(daily["model_events"].mean()),
        "mean_absolute_daily_difference": float(daily["absolute_difference"].mean()),
        "pearson_r": float(r),
        "pearson_p": float(p),
        "zero_handling": (
            "A zero is inserted only when one catalog has no event on a date "
            "represented by the other catalog; unobserved calendar dates are omitted."
        ),
        "inputs": {
            "manual_events": str(args.manual_events.resolve()),
            "model_events": str(args.model_events.resolve()),
        },
    }
    (output / "daily_event_count_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    (output / "daily_event_count_comparison_caption.txt").write_text(
        FIGURE_CAPTION + "\n"
    )

    x = np.arange(len(daily))
    figure, axes = plt.subplots(
        2,
        1,
        figsize=FIGURE_SIZE,
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1]},
        constrained_layout=True,
    )
    width = grouped_bar_width(2)
    axes[0].bar(
        x - width / 2,
        daily["manual_events"],
        width,
        color=REFERENCE_BLUE,
        label="Reference tracks",
        **bar_style(),
    )
    axes[0].bar(
        x + width / 2,
        daily["model_events"],
        width,
        color=AUTOMATED_ORANGE,
        label="Automated tracks",
        **bar_style(),
    )
    axes[0].set_ylabel("Number of provisionally linked tracks")
    axes[0].set_title("(a) Daily track counts")
    axes[0].legend(loc="upper left", ncol=2, **legend_style())
    style_axis(axes[0])

    differences = daily["model_minus_manual"].to_numpy()
    axes[1].bar(
        x,
        differences,
        color=DIFFERENCE_BLACK,
        width=TOTAL_GROUP_WIDTH,
        **bar_style(),
    )
    axes[1].axhline(0, color=DIFFERENCE_BLACK, linewidth=ZERO_LINE_WIDTH)
    axes[1].set_ylabel("Automated − reference")
    axes[1].set_xlabel("Observing date")
    axes[1].set_title("(b) Daily count difference")
    style_axis(axes[1])

    step = max(1, len(daily) // 15)
    ticks = np.arange(0, len(daily), step)
    axes[1].set_xticks(ticks)
    axes[1].set_xticklabels(
        [daily.index[index].strftime("%Y-%m-%d") for index in ticks],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    figure.suptitle(
        "Daily counts of provisionally linked reference and automated tracks"
    )
    save_manuscript_figure(figure, output, "daily_event_count_comparison")
    plt.close(figure)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
