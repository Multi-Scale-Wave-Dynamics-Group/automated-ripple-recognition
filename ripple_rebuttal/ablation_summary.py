"""Aggregate completed reconstructed-patch ablation runs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .utils import write_csv, write_json


def summarize(run_root: Path, output: Path, expected_runs: int = 12) -> None:
    import numpy as np

    paths = sorted(run_root.glob("repeat_*/*/metrics.json"))
    records = [json.loads(path.read_text()) for path in paths]
    records = [record for record in records if record.get("status") == "COMPLETED"]
    if len(records) != expected_runs:
        raise RuntimeError(f"expected {expected_runs} completed runs, found {len(records)} under {run_root}")
    rows = []
    for record in records:
        metric = record["metrics"]["test"]
        validation = record["metrics"]["validation"]
        rows.append({
            "split_repeat": record["split_repeat"], "random_seed": record["random_seed"],
            "normalization": record["normalization"], "architecture": record["architecture"],
            "negative_set": record["negative_set"], "train_patches": record["counts"]["train"],
            "validation_patches": record["counts"]["validation"], "test_patches": record["counts"]["test"],
            "patch_accuracy": metric["accuracy"], "patch_balanced_accuracy": metric["balanced_accuracy"],
            "patch_precision": metric["precision"], "patch_recall": metric["recall"],
            "patch_specificity": metric["specificity"], "patch_f1": metric["f1"],
            "patch_pr_auc": metric["pr_auc"], "patch_roc_auc": metric["roc_auc"],
            "brier_score": metric["brier_score"], "expected_calibration_error": metric["expected_calibration_error"],
            "validation_precision": validation["precision"], "validation_recall": validation["recall"],
            "validation_f1": validation["f1"], "validation_pr_auc": validation["pr_auc"],
            "validation_roc_auc": validation["roc_auc"], "validation_loss": validation["loss"],
            "best_epoch": record["best_epoch"], "stopping_epoch": record["stopping_epoch"],
            "training_time_seconds": record["training_time_seconds"],
            "inference_time_seconds": record["inference_time_seconds"],
            "trainable_parameters": record["trainable_parameters"],
            "checkpoint_path": record["checkpoint_path"], "config_path": record["config_path"],
            "status": record["status"],
        })
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "individual_runs.csv", rows)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["normalization"], row["architecture"])].append(row)
    metrics = ("patch_accuracy", "patch_balanced_accuracy", "patch_precision", "patch_recall",
               "patch_specificity", "patch_f1", "patch_pr_auc", "patch_roc_auc",
               "brier_score", "expected_calibration_error", "validation_precision",
               "validation_recall", "validation_f1", "validation_pr_auc", "validation_roc_auc",
               "validation_loss")
    aggregate = []
    for (normalization, architecture), items in sorted(grouped.items()):
        row = {"normalization": normalization, "architecture": architecture, "runs": len(items)}
        for name in metrics:
            values = np.asarray([float(item[name]) for item in items])
            row[f"{name}_mean"] = float(values.mean())
            row[f"{name}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
        aggregate.append(row)
    write_csv(output / "aggregate_mean_std.csv", aggregate)
    write_json(output / "summary.json", {"status": "COMPLETED", "run_count": len(rows),
                                          "individual_runs": str((output / 'individual_runs.csv').resolve()),
                                          "aggregate": aggregate})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-runs", type=int, default=12)
    args = parser.parse_args()
    summarize(args.run_root.resolve(), args.output.resolve(), args.expected_runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
