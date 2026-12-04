"""Merge patch and validation-deployment results for all ablation runs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .utils import write_csv, write_json


def summarize(patch_root: Path, deployment_root: Path, output: Path) -> None:
    import numpy as np

    rows = []
    for result_path in sorted(deployment_root.glob("repeat_*/*/results/metrics.json")):
        run_name = result_path.parents[1].name
        repeat = int(result_path.parents[2].name.split("_")[-1])
        patch = json.loads((patch_root / f"repeat_{repeat}" / run_name / "metrics.json").read_text())
        deploy = json.loads(result_path.read_text())
        seasonal = {row["season"]: row for row in csv.DictReader((result_path.parent / "seasonal_exposure_rates.csv").open())}
        hours = float(deploy["usable_observing_hours"])
        rows.append({
            "split_repeat": repeat, "random_seed": patch["random_seed"],
            "normalization": patch["normalization"], "architecture": patch["architecture"],
            "patch_validation_f1": patch["metrics"]["validation"]["f1"],
            "patch_validation_pr_auc": patch["metrics"]["validation"]["pr_auc"],
            "patch_validation_roc_auc": patch["metrics"]["validation"]["roc_auc"],
            "manual_events": deploy["manual_events"], "automated_events": deploy["automated_events"],
            "matched_events": deploy["matched_events"], "manual_only_events": deploy["manual_only_events"],
            "automated_only_candidates": deploy["automated_only_candidates"],
            "manual_catalog_recovery": deploy["manual_catalog_recovery"],
            "automated_match_fraction": deploy["automated_match_fraction"],
            "usable_observing_hours": hours,
            "automated_only_per_100_hours": 100 * deploy["automated_only_candidates"] / hours if hours else None,
            "autumn_automated_only_per_100_hours": seasonal.get("autumn", {}).get("automated_only_per_100_hours", "NA"),
            "status": "COMPLETED_VALIDATION_ONLY",
        })
    if len(rows) != 12:
        raise RuntimeError(f"expected 12 deployment results, found {len(rows)}")
    output.mkdir(parents=True, exist_ok=True); write_csv(output / "individual_runs.csv", rows)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows: grouped[(row["normalization"], row["architecture"])].append(row)
    metrics = ("patch_validation_f1", "patch_validation_pr_auc", "manual_catalog_recovery",
               "automated_match_fraction", "automated_only_per_100_hours")
    aggregate = []
    for (normalization, architecture), items in sorted(grouped.items()):
        row = {"normalization": normalization, "architecture": architecture, "runs": len(items)}
        for metric in metrics:
            values = np.asarray([float(item[metric]) for item in items if item[metric] not in (None, "NA")])
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else None
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
        aggregate.append(row)
    write_csv(output / "aggregate_mean_std.csv", aggregate)
    write_json(output / "summary.json", {"status": "COMPLETED_VALIDATION_ONLY", "runs": len(rows),
                                          "operating_point": {"score_threshold": 0.90,
                                                              "temporal_centroid_gate_pixels": 8,
                                                              "match_gate_pixels": 20},
                                          "aggregate": aggregate})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-root", type=Path, required=True)
    parser.add_argument("--deployment-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); summarize(args.patch_root.resolve(), args.deployment_root.resolve(), args.output.resolve()); return 0


if __name__ == "__main__":
    raise SystemExit(main())
