#!/usr/bin/env python3
"""Validate completeness and internal consistency of revision outputs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import yaml

from revision_utils import ROOT, write_text

REQUIRED_CSV = [
    "patch_metrics.csv", "patch_confusion_matrix.csv", "event_metrics.csv", "event_matches.csv",
    "model_only_events.csv", "manual_only_events.csv", "daily_counts.csv", "daily_correlation.csv",
    "seasonal_counts.csv", "local_time_counts.csv", "lifetime_counts.csv", "direction_counts.csv",
    "threshold_sensitivity.csv", "normalization_sensitivity.csv",
]
REQUIRED_FIGURES = [
    "fig2_training_curves_revised", "fig3_detection_example_revised", "fig4_daily_counts_two_panel",
    "fig5_seasonal_counts_colorblind", "fig6_local_time_counts_colorblind",
    "fig7_lifetime_distributions_revised", "fig8_direction_distributions_colorblind",
    "figS1_model_only_detection_examples", "figS2_threshold_sensitivity", "figS3_normalization_comparison_examples",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    checks: list[tuple[str, bool, str]] = []
    metrics = ROOT / "revision_outputs/metrics"
    figures = ROOT / "revision_outputs/figures"
    for name in REQUIRED_CSV:
        path = metrics / name
        checks.append((f"CSV {name}", path.exists(), str(path.relative_to(ROOT))))
    for stem in REQUIRED_FIGURES:
        for suffix in (".pdf", ".png"):
            path = figures / f"{stem}{suffix}"
            checks.append((f"Figure {stem}{suffix}", path.exists(), str(path.relative_to(ROOT))))
    event_definition = ROOT / "revision_outputs/diagnostics/event_matching_definition.md"
    definition_text = event_definition.read_text() if event_definition.exists() else ""
    checks.append(("Event recovery formula documented", "Event recovery rate =" in definition_text, str(event_definition.relative_to(ROOT))))
    lifetime = ROOT / "revision_outputs/diagnostics/lifetime_interpretation.md"
    checks.append(("Figure 7 diagnostic", lifetime.exists(), str(lifetime.relative_to(ROOT))))
    author_inputs = ROOT / "revision_outputs/diagnostics/author_inputs_needed.md"
    checks.append(("Missing-data TODOs", author_inputs.exists() and "test" in author_inputs.read_text().lower(), str(author_inputs.relative_to(ROOT))))
    snippets = ROOT / "revision_outputs/manuscript_snippets"
    objective_hits = []
    for path in snippets.glob("*.md"):
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"\bobjective\b", line, re.I):
                objective_hits.append(f"{path.name}:{line_number}")
    checks.append(("No unsupported objective language in snippets", not objective_hits, ", ".join(objective_hits)))
    config = yaml.safe_load((ROOT / "analysis/revision_config.yaml").read_text())
    manual, model = config["figures"]["color_manual"].lower(), config["figures"]["color_model"].lower()
    red_green = {manual, model} <= {"red", "green", "#ff0000", "#00ff00", "#008000"}
    checks.append(("Manual/model palette is not red-green-only", not red_green, f"manual={manual}, model={model}"))
    if (metrics / "patch_metrics.csv").exists() and (ROOT / "revision_outputs/tables/table_patch_metrics.tex").exists():
        patch = pd.read_csv(metrics / "patch_metrics.csv").iloc[0]
        table = (ROOT / "revision_outputs/tables/table_patch_metrics.tex").read_text()
        checks.append(("Patch table contains CSV accuracy", f"{patch.accuracy:.3f}" in table, f"accuracy={patch.accuracy:.3f}"))
    passed = sum(ok for _, ok, _ in checks)
    status = "PASS" if passed == len(checks) else "FAIL"
    lines = [f"Revision output validation: {status}", f"Passed {passed}/{len(checks)} checks", ""]
    lines += [f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}" for name, ok, detail in checks]
    write_text("\n".join(lines), "revision_outputs/logs/validation_report.txt")
    print("\n".join(lines))
    if status == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
