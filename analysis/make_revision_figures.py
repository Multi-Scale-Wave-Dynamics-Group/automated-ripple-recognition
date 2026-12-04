#!/usr/bin/env python3
"""Generate colorblind-safe revised manuscript Figures 2 and 4--8."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from revision_utils import DEFAULT_CONFIG, ROOT, load_config, resolve_path, save_figure, write_csv, write_text

SEASONS = ["Spring", "Summer", "Autumn", "Winter"]
MANUSCRIPT_TEXT_SIZE = 18
MANUSCRIPT_TITLE_SIZE = 20


def _manuscript_font_family() -> str:
    """Use Times New Roman, or the system's metrically equivalent Times face."""
    for family in ("Times New Roman", "Times"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        return family
    return "STIXGeneral"


def _style(config: dict) -> None:
    plt.rcParams.update({
        "font.size": config["figures"]["font_size"],
        "axes.labelsize": config["figures"]["font_size"],
        "axes.titlesize": config["figures"]["font_size"] + 1,
        "legend.fontsize": config["figures"]["font_size"] - 1,
        "lines.linewidth": config["figures"]["linewidth"],
    })


def plot_training_curves(config: dict) -> None:
    plt.rcParams.update({
        "font.family": _manuscript_font_family(),
        "font.size": MANUSCRIPT_TEXT_SIZE,
        "axes.labelsize": MANUSCRIPT_TEXT_SIZE,
        "axes.titlesize": MANUSCRIPT_TEXT_SIZE,
        "legend.fontsize": MANUSCRIPT_TEXT_SIZE,
        "xtick.labelsize": MANUSCRIPT_TEXT_SIZE,
        "ytick.labelsize": MANUSCRIPT_TEXT_SIZE,
    })
    se_path = resolve_path(config["paths"]["training_log"])
    cnn_path = resolve_path(config["paths"]["baseline_training_log"])
    assert se_path and cnn_path
    histories = {"SE-CNN": pd.read_csv(se_path), "baseline CNN": pd.read_csv(cnn_path)}
    for name, frame in histories.items():
        if frame.epoch.duplicated().any():
            raise ValueError(f"{name} history has duplicate epochs: {frame}")
    colors = {"SE-CNN": config["figures"]["color_model"], "baseline CNN": config["figures"]["color_manual"]}
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.4), sharex=True, constrained_layout=True)
    for name, frame in histories.items():
        color = colors[name]
        axes[0, 0].plot(frame.epoch, frame.train_f1, color=color, linestyle="--", alpha=0.65, label=f"{name} train")
        axes[0, 0].plot(frame.epoch, frame.val_f1, color=color, label=f"{name} validation")
        axes[0, 1].plot(frame.epoch, frame.val_precision, color=color, label=name)
        axes[1, 0].plot(frame.epoch, frame.val_recall, color=color, label=name)
        axes[1, 1].plot(frame.epoch, frame.val_loss, color=color, label=name)
        drops = frame.val_f1.diff()
        marked = drops.nsmallest(3)
        for idx, delta in marked.items():
            if delta < -0.05:
                row = frame.loc[idx]
                axes[0, 0].scatter(row.epoch, row.val_f1, s=28, facecolor="none", edgecolor="#D55E00", linewidth=1.2, zorder=5)
    titles = ["(a) Training and validation F1", "(b) Validation precision", "(c) Validation recall", "(d) Validation loss"]
    for ax, title in zip(axes.ravel(), titles, strict=True):
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.25)
        ax.set_xlabel("Epoch")
    for ax in axes.ravel()[:3]:
        ax.set_ylim(0, 1.02)
    axes[0, 0].set_ylabel("F1-score")
    axes[0, 1].set_ylabel("Precision")
    axes[1, 0].set_ylabel("Recall")
    axes[1, 1].set_ylabel("Cross-entropy loss")
    axes[0, 0].legend(ncol=2)
    axes[0, 1].legend()
    fig.suptitle(
        "SE-CNN and Baseline CNN Training and Validation Performance",
        fontsize=MANUSCRIPT_TITLE_SIZE,
    )
    save_figure(fig, "revision_outputs/figures/fig2_training_curves_revised", config)

    lines = [
        "# Validation F1-drop diagnosis",
        "",
        "The available histories contain weighted validation precision, recall, and F1 for a 194-patch validation split. They are not independent test histories.",
        "",
    ]
    for name, frame in histories.items():
        work = frame.assign(delta_f1=frame.val_f1.diff(), delta_precision=frame.val_precision.diff(), delta_recall=frame.val_recall.diff())
        lines.append(f"## {name}")
        for _, row in work.nsmallest(3, "delta_f1").iterrows():
            if pd.isna(row.delta_f1):
                continue
            ap, ar = abs(row.delta_precision), abs(row.delta_recall)
            driver = "precision" if ap > ar * 1.25 else "recall" if ar > ap * 1.25 else "both"
            lines.append(f"- Epoch {int(row.epoch)}: ΔF1={row.delta_f1:+.3f}, Δprecision={row.delta_precision:+.3f}, Δrecall={row.delta_recall:+.3f}; {driver}-driven by this descriptive rule.")
        lines.append("")
    lines += [
        "The current code applies `RandomRotation(180)` to validation samples, so the validation set changes stochastically each epoch. This is direct evidence for augmentation-driven variability. The small validation size may amplify it, and nondeterministic GPU execution may add variation. The learning-rate schedule changes at epochs 10, 20, and 30, but temporal coincidence alone is not sufficient to assign causality. A definitive diagnosis requires fixed validation preprocessing and preferably saved per-epoch validation predictions.",
    ]
    write_text("\n".join(lines), "revision_outputs/diagnostics/f1_drop_diagnosis.md")


def plot_daily(config: dict) -> None:
    daily = pd.read_csv(ROOT / "revision_outputs/metrics/daily_counts.csv", parse_dates=["date"])
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True, constrained_layout=True, height_ratios=[2, 1])
    axes[0].plot(daily.date, daily.manual_count, color=config["figures"]["color_manual"], marker="o", markersize=2.4, label="Manual")
    axes[0].plot(daily.date, daily.automated_count, color=config["figures"]["color_model"], marker="s", markersize=2.2, label="SE-CNN")
    axes[0].set_ylabel("Events day$^{-1}$")
    axes[0].legend()
    axes[0].set_title("(a) Daily event counts", loc="left")
    axes[1].plot(daily.date, daily.difference, color=config["figures"]["color_difference"])
    axes[1].axhline(0, color=config["figures"]["color_uncertain"], linestyle="--", linewidth=1)
    axes[1].set_ylabel("SE-CNN − manual")
    axes[1].set_xlabel("Date")
    axes[1].set_title("(b) Daily count difference", loc="left")
    for ax in axes:
        ax.grid(alpha=0.2)
    save_figure(fig, "revision_outputs/figures/fig4_daily_counts_two_panel", config)


def plot_seasonal(config: dict) -> None:
    plt.rcParams.update({
        "font.family": _manuscript_font_family(),
        "font.size": MANUSCRIPT_TEXT_SIZE,
        "axes.labelsize": MANUSCRIPT_TEXT_SIZE,
        "axes.titlesize": MANUSCRIPT_TEXT_SIZE,
        "legend.fontsize": MANUSCRIPT_TEXT_SIZE,
        "xtick.labelsize": MANUSCRIPT_TEXT_SIZE,
        "ytick.labelsize": MANUSCRIPT_TEXT_SIZE,
    })
    # Total provisional event catalogs derived from every eligible manual
    # annotation and retained radius-150 model component. The model components
    # use the interpolated/Hamming-smoothed score threshold > 0.99. Manual and
    # model detections are linked separately within observing nights using the
    # recorded 10-pixel, 121.5-second continuation rule.
    source = pd.read_csv(
        ROOT / "revision_outputs/source_data/total_event_catalog_r150_threshold099/seasonal_event_summary.csv"
    )
    source["season"] = source.season.str.capitalize()
    data = (
        source.set_index("season")
        .reindex(SEASONS)
        .rename(columns={
            "manual_event_tracks": "Manual",
            "model_event_tracks": "SE-CNN",
        })[["Manual", "SE-CNN"]]
    )
    data["difference"] = data["SE-CNN"] - data["Manual"]
    write_csv(
        data.reset_index(),
        "revision_outputs/metrics/seasonal_total_event_catalog_r150_threshold099.csv",
    )
    x = np.arange(4)
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.2), constrained_layout=True)
    width = 0.36
    axes[0].bar(x - width / 2, data["Manual"], width, color=config["figures"]["color_manual"], label="Manual")
    axes[0].bar(x + width / 2, data["SE-CNN"], width, color=config["figures"]["color_model"], label="SE-CNN")
    for index, value in enumerate(data["Manual"]): axes[0].text(index - width / 2, value, str(int(value)), ha="center", va="bottom", fontsize=MANUSCRIPT_TEXT_SIZE)
    for index, value in enumerate(data["SE-CNN"]): axes[0].text(index + width / 2, value, str(int(value)), ha="center", va="bottom", fontsize=MANUSCRIPT_TEXT_SIZE)
    axes[0].set_xticks(x, SEASONS, rotation=20)
    axes[0].set_ylabel("Provisional event-track count")
    axes[0].set_title("(a) Total event catalogs at score > 0.99", loc="left")
    axes[0].legend()
    axes[1].bar(x, data.difference, color=np.where(data.difference >= 0, config["figures"]["color_model_only"], config["figures"]["color_manual_only"]))
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_xticks(x, SEASONS, rotation=20)
    axes[1].set_ylabel("SE-CNN − manual")
    axes[1].set_title("(b) Seasonal difference", loc="left")
    fig.suptitle(
        "Seasonal Total Event Catalogs within a 150-Pixel Radius",
        fontsize=MANUSCRIPT_TITLE_SIZE,
    )
    save_figure(fig, "revision_outputs/figures/fig5_seasonal_counts_colorblind", config)


def plot_local_time(config: dict) -> None:
    data = pd.read_csv(ROOT / "revision_outputs/metrics/local_time_counts.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), sharex=True, constrained_layout=True)
    for ax, season in zip(axes.ravel(), SEASONS, strict=True):
        sub = data[data.season == season]
        for source, color in (("Manual", config["figures"]["color_manual"]), ("SE-CNN", config["figures"]["color_model"])):
            values = sub[sub.source == source].sort_values("local_hour")
            ax.step(values.local_hour, values["count"], where="mid", color=color, label=f"{source} (n={values['count'].sum()})")
        ax.set_title(season)
        ax.set_ylabel("Event count")
        ax.set_xticks(range(0, 24, 4))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=6.5)
    for ax in axes[-1]: ax.set_xlabel("Local time hour")
    save_figure(fig, "revision_outputs/figures/fig6_local_time_counts_colorblind", config)


def plot_lifetimes(config: dict) -> None:
    data = pd.read_csv(ROOT / "revision_outputs/metrics/lifetime_counts.csv")
    labels = list(dict.fromkeys(data.lifetime_bin))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), sharex=True, constrained_layout=True)
    for ax, season in zip(axes.ravel(), SEASONS, strict=True):
        sub = data[data.season == season].set_index("lifetime_bin").reindex(labels).fillna(0)
        ax.bar(np.arange(len(labels)), sub.automated_count, color=config["figures"]["color_model"], label=f"SE-CNN (n={int(sub.automated_count.sum())})")
        ax.text(0.98, 0.94, "Manual durations unavailable", transform=ax.transAxes, ha="right", va="top", color=config["figures"]["color_manual"], fontsize=7)
        ax.set_title(season)
        ax.set_ylabel("Event count")
        ax.legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xticks(np.arange(len(labels)), labels, rotation=40, ha="right")
        ax.set_xlabel("Automated linked duration (min)")
    save_figure(fig, "revision_outputs/figures/fig7_lifetime_distributions_revised", config)


def plot_directions(config: dict) -> None:
    data = pd.read_csv(ROOT / "revision_outputs/metrics/direction_counts.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), sharex=True, constrained_layout=True)
    width = 12
    for ax, season in zip(axes.ravel(), SEASONS, strict=True):
        sub = data[data.season == season]
        manual = sub[sub.source == "Manual"].sort_values("direction_bin_start")
        model = sub[sub.source == "SE-CNN"].sort_values("direction_bin_start")
        ax.bar(manual.direction_bin_start - width / 2, manual.percentage, width, color=config["figures"]["color_manual"], label=f"Manual (n={manual['count'].sum()})")
        ax.bar(model.direction_bin_start + width / 2, model.percentage, width, color=config["figures"]["color_model"], label=f"SE-CNN (n={model['count'].sum()})")
        ax.set_title(season)
        ax.set_ylabel("Percent")
        ax.legend(fontsize=6.5)
    for ax in axes[-1]:
        ax.set_xticks([0, 90, 180, 270], ["N\n0°", "E\n90°", "S\n180°", "W\n270°"])
        ax.set_xlabel("Image-plane motion direction")
    save_figure(fig, "revision_outputs/figures/fig8_direction_distributions_colorblind", config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--figures", default="2,4,5,6,7,8")
    args = parser.parse_args()
    config = load_config(args.config)
    selected = {value.strip() for value in args.figures.split(",")}
    functions = {"2": plot_training_curves, "4": plot_daily, "5": plot_seasonal, "6": plot_local_time, "7": plot_lifetimes, "8": plot_directions}
    for key in selected:
        _style(config)
        functions[key](config)
    print("generated figures", ", ".join(sorted(selected)))


if __name__ == "__main__":
    main()
