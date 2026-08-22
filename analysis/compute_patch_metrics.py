#!/usr/bin/env python3
"""Compute patch classification metrics from predictions or a saved matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from revision_utils import DEFAULT_CONFIG, ROOT, latex_table, load_config, resolve_path, write_csv, write_text


def metrics_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[dict[str, float | int], np.ndarray]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], average=None, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision[0],
        "recall": recall[0],
        "f1": f1[0],
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "n_samples": int(matrix.sum()),
        "n_ripple": int(tp + fn),
        "n_non_ripple": int(tn + fp),
    }, matrix


def metrics_from_matrix(matrix: np.ndarray) -> dict[str, float | int]:
    if matrix.shape != (2, 2):
        raise ValueError(f"expected 2x2 confusion matrix, got {matrix.shape}")
    tn, fp, fn, tp = matrix.astype(int).ravel()
    total = matrix.sum()
    return {
        "accuracy": (tp + tn) / total,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "n_samples": int(total),
        "n_ripple": tp + fn,
        "n_non_ripple": tn + fp,
    }


def _select_clean_best_matrix(training_log: Path) -> tuple[Path, int]:
    history = pd.read_csv(training_log)
    if history["epoch"].duplicated().any():
        raise ValueError(f"{training_log} has duplicate epochs and is not a clean run")
    epoch = int(history.loc[history["val_loss"].idxmin(), "epoch"])
    matrix = training_log.parent / "reports" / f"confusion_matrix_epoch{epoch}.npy"
    if not matrix.exists():
        raise FileNotFoundError(matrix)
    return matrix, epoch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--predictions", help="CSV with y_true/y_pred and optional split/model columns")
    parser.add_argument("--confusion-matrix", help="2x2 NumPy matrix; defaults to best clean SE-CNN validation epoch")
    parser.add_argument("--model", default="SE-CNN")
    parser.add_argument("--split", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    source: Path
    selected_epoch: int | None = None
    if args.predictions:
        source = resolve_path(args.predictions)
        assert source is not None
        predictions = pd.read_csv(source)
        if args.split and "split" in predictions:
            predictions = predictions[predictions["split"].astype(str).str.lower() == args.split.lower()]
        if args.model and "model" in predictions:
            selected = predictions[predictions["model"].astype(str).str.lower() == args.model.lower()]
            if len(selected):
                predictions = selected
        metric, matrix = metrics_from_arrays(predictions["y_true"].to_numpy(), predictions["y_pred"].to_numpy())
        evaluation_split = args.split or (predictions["split"].iloc[0] if "split" in predictions and predictions["split"].nunique() == 1 else "unspecified")
    else:
        if args.confusion_matrix:
            source = resolve_path(args.confusion_matrix)
            assert source is not None
        else:
            training_log = resolve_path(config["paths"]["training_log"])
            assert training_log is not None
            source, selected_epoch = _select_clean_best_matrix(training_log)
        matrix = np.load(source)
        metric = metrics_from_matrix(matrix)
        evaluation_split = args.split or "validation"
    metric.update({"model": args.model, "evaluation_split": evaluation_split, "source_file": str(source.relative_to(ROOT)), "selected_epoch": selected_epoch})
    frame = pd.DataFrame([metric])
    matrix_frame = pd.DataFrame(matrix.astype(int), index=["actual_non_ripple", "actual_ripple"], columns=["predicted_non_ripple", "predicted_ripple"])
    matrix_long = matrix_frame.rename_axis("actual_class").reset_index()
    write_csv(frame, "revision_outputs/metrics/patch_metrics.csv")
    write_csv(matrix_long, "revision_outputs/metrics/patch_confusion_matrix.csv")
    write_text(latex_table(frame.drop(columns=["source_file"]), "Patch-level classification metrics.", "tab:patch_metrics"), "revision_outputs/tables/table_patch_metrics.tex")
    write_text(latex_table(matrix_long, "Patch-level confusion matrix.", "tab:patch_confusion"), "revision_outputs/tables/table_patch_confusion_matrix.tex")
    reported = config["manuscript_reported"]
    lines = [
        "# Patch metric comparison",
        "",
        f"The available result is a **{evaluation_split}** result, not an independently identified test set.",
        f"Source: `{source.relative_to(ROOT)}`" + (f", selected by minimum validation loss at epoch {selected_epoch}." if selected_epoch else "."),
        "",
        "| Metric | Manuscript reported | Recomputed | Difference |",
        "|---|---:|---:|---:|",
    ]
    for key, report_key in (("accuracy", "patch_accuracy"), ("precision", "patch_precision"), ("recall", "patch_recall"), ("f1", "patch_f1")):
        lines.append(f"| {key} | {reported[report_key]:.3f} | {metric[key]:.3f} | {metric[key] - reported[report_key]:+.3f} |")
    lines += [
        "",
        "Possible discrepancies include use of validation rather than test data, selection by validation loss, positive-class versus weighted averaging, and stochastic rotation being applied to validation images in the current training code. Manuscript values must not be replaced until the authoritative test export and model run are confirmed.",
    ]
    write_text("\n".join(lines), "revision_outputs/diagnostics/patch_metric_comparison.md")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
