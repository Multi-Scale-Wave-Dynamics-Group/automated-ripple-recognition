"""Generate print-readable figures for the reconstructed patch ablation."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def generate(run_root: Path, summary_path: Path, output: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import precision_recall_curve

    output.mkdir(parents=True, exist_ok=True)
    aggregate = list(csv.DictReader(summary_path.open()))
    labels = [f"{r['normalization']}\n{r['architecture']}" for r in aggregate]
    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    hatches = ["//", "\\\\", "..", "xx"]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = np.arange(len(labels))
    means = [float(r["validation_f1_mean"]) for r in aggregate]
    errors = [float(r["validation_f1_std"]) for r in aggregate]
    bars = ax.bar(x, means, yerr=errors, color=colors, edgecolor="black", capsize=4)
    for bar, hatch in zip(bars, hatches): bar.set_hatch(hatch)
    ax.set_xticks(x, labels); ax.set_ylabel("Validation F1 (mean ± SD)"); ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=.25); fig.tight_layout()
    for suffix in ("pdf", "png"): fig.savefig(output / f"patch_ablation_validation.{suffix}", dpi=220)
    plt.close(fig)

    grouped: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for metrics_path in sorted(run_root.glob("repeat_*/*/metrics.json")):
        record = json.loads(metrics_path.read_text())
        key = (record["normalization"], record["architecture"])
        with (metrics_path.parent / "predictions.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["split"] == "validation": grouped[key].append((int(row["class_index"]), float(row["model_score"])))
    styles = ["-", "--", "-.", ":"]
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for (key, values), color, style in zip(sorted(grouped.items()), colors, styles):
        truth, score = np.array([v[0] for v in values]), np.array([v[1] for v in values])
        precision, recall, _ = precision_recall_curve(truth, score)
        ax.plot(recall, precision, color=color, linestyle=style, linewidth=2, label=" / ".join(key))
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1)); ax.grid(alpha=.25); ax.legend(frameon=False)
    fig.tight_layout()
    for suffix in ("pdf", "png"): fig.savefig(output / f"validation_precision_recall.{suffix}", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", label="perfect calibration")
    for (key, values), color, style in zip(sorted(grouped.items()), colors, styles):
        truth, score = np.array([v[0] for v in values]), np.array([v[1] for v in values])
        observed, predicted = calibration_curve(truth, score, n_bins=10, strategy="uniform")
        ax.plot(predicted, observed, color=color, linestyle=style, marker="o", label=" / ".join(key))
    ax.set(xlabel="Mean model score", ylabel="Observed ripple-label fraction", xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=9); fig.tight_layout()
    for suffix in ("pdf", "png"): fig.savefig(output / f"validation_calibration.{suffix}", dpi=220)
    plt.close(fig)

    for metrics_path in sorted(run_root.glob("repeat_*/*/metrics.json")):
        record = json.loads(metrics_path.read_text())
        history = list(csv.DictReader((metrics_path.parent / "history.csv").open()))
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
        epoch = [int(row["epoch"]) for row in history]
        axes[0].plot(epoch, [float(row["train_loss"]) for row in history], color=colors[0], label="train")
        axes[0].plot(epoch, [float(row["validation_loss"]) for row in history], color=colors[1], linestyle="--", label="validation")
        axes[0].axvline(record["best_epoch"], color="black", linestyle=":", label="best checkpoint")
        axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss"); axes[0].legend(frameon=False)
        axes[1].plot(epoch, [float(row["validation_precision"]) for row in history], color=colors[0], label="precision")
        axes[1].plot(epoch, [float(row["validation_recall"]) for row in history], color=colors[1], linestyle="--", label="recall")
        axes[1].plot(epoch, [float(row["validation_f1"]) for row in history], color=colors[2], linestyle="-.", label="F1")
        axes[1].set(xlabel="Epoch", ylabel="Validation metric", ylim=(0, 1)); axes[1].legend(frameon=False)
        for ax in axes: ax.grid(alpha=.2)
        fig.tight_layout(); name = metrics_path.parent.name
        for suffix in ("pdf", "png"): fig.savefig(output / f"training_{name}.{suffix}", dpi=200)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); generate(args.run_root.resolve(), args.summary.resolve(), args.output.resolve()); return 0


if __name__ == "__main__":
    raise SystemExit(main())
