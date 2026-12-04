"""Aggregate and plot validation-only post-processing sweeps."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .utils import write_csv, write_json


def summarize(root: Path, output: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    rows = []
    for path in sorted(root.glob("repeat_*/*/sweep.csv")):
        repeat = int(path.parents[1].name.split("_")[-1]); parts = path.parent.name.split("_")
        normalization, architecture = parts[0], parts[1]
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                rows.append({"split_repeat": repeat, "normalization": normalization,
                             "architecture": architecture, **row})
    output.mkdir(parents=True, exist_ok=True); write_csv(output / "all_combinations.csv", rows)
    grouped: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    keys = ("normalization", "architecture", "score_threshold",
            "spatial_link_distance_pixels", "allowed_missing_frames")
    for row in rows: grouped[tuple(row[key] for key in keys)].append(row)
    aggregate = []
    for key, items in sorted(grouped.items()):
        recovery = np.asarray([float(item["manual_catalog_recovery"]) for item in items])
        burden = np.asarray([float(item["automated_only_per_100_hours"]) for item in items])
        aggregate.append({**dict(zip(keys, key)), "runs": len(items),
                          "manual_catalog_recovery_mean": float(recovery.mean()),
                          "manual_catalog_recovery_std": float(recovery.std(ddof=1)),
                          "automated_only_per_100_hours_mean": float(burden.mean()),
                          "automated_only_per_100_hours_std": float(burden.std(ddof=1))})
    write_csv(output / "aggregate_combinations.csv", aggregate)
    maximum = max(float(row["manual_catalog_recovery_mean"]) for row in aggregate)
    write_json(output / "selection_summary.json", {
        "status": "NO_SETTING_MET_RECOVERY_CONSTRAINT" if maximum < 0.90 else "ELIGIBLE_SETTINGS_EXIST",
        "maximum_mean_manual_catalog_recovery": maximum,
        "minimum_required_recovery": 0.90, "selection_split": "validation",
    })
    colors = {("mad", "vanilla"): "#0072B2", ("mad", "secnn"): "#E69F00",
              ("standard", "vanilla"): "#009E73", ("standard", "secnn"): "#CC79A7"}
    markers = {("mad", "vanilla"): "o", ("mad", "secnn"): "s",
               ("standard", "vanilla"): "^", ("standard", "secnn"): "D"}
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    for key in colors:
        selected = [row for row in aggregate if (row["normalization"], row["architecture"]) == key]
        ax.scatter([float(row["automated_only_per_100_hours_mean"]) for row in selected],
                   [float(row["manual_catalog_recovery_mean"]) for row in selected],
                   s=22, alpha=.65, color=colors[key], marker=markers[key], label=" / ".join(key))
    ax.axhline(.90, color="black", linestyle="--", label="90% recovery constraint")
    ax.set(xlabel="Automated-only candidates per 100 usable hours",
           ylabel="Manual-catalog recovery", ylim=(0, 1))
    ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=9); fig.tight_layout()
    for suffix in ("pdf", "png"): fig.savefig(output / f"validation_pareto.{suffix}", dpi=220)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); summarize(args.root.resolve(), args.output.resolve()); return 0


if __name__ == "__main__":
    raise SystemExit(main())
