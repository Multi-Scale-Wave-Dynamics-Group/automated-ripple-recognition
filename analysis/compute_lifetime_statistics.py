#!/usr/bin/env python3
"""Export defensible lifetime statistics and the required interpretation audit."""

from __future__ import annotations

import argparse

import pandas as pd

from revision_utils import DEFAULT_CONFIG, ROOT, load_config, season_from_month, write_csv, write_text

BINS = [0, 5, 10, 20, 40, 60, 120, float("inf")]
LABELS = ["[0,5)", "[5,10)", "[10,20)", "[20,40)", "[40,60)", "[60,120)", "[120,inf)"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    model = pd.read_csv(ROOT / "revision_outputs/source_data/standardized_automated_events.csv")
    model["start_time"] = pd.to_datetime(model.start_time)
    model["season"] = model.start_time.dt.month.map(lambda month: season_from_month(month, config["seasons"]))
    model["lifetime_bin"] = pd.cut(model.lifetime_minutes, BINS, labels=LABELS, right=False)
    counts = model.groupby(["season", "lifetime_bin"], observed=False).size().rename("automated_count").reset_index()
    # Raw manual annotations have no authoritative start/end or event IDs. Do
    # not turn provisional links into a claimed manual lifetime distribution.
    counts["manual_count"] = pd.NA
    counts["manual_comparable"] = False
    write_csv(counts, "revision_outputs/metrics/lifetime_counts.csv")
    n_long = int((model.lifetime_minutes > 5).sum())
    diagnostic = f"""# Lifetime interpretation

- Manual and automated lifetimes cannot currently be computed using an author-confirmed identical rule. The manual source files contain frame timestamps and point coordinates, not authoritative event start/end times.
- The older `plot_ripple_hour_distribution.py` explicitly assigned every manual annotation to the first lifetime bin. Consequently, its red manual bars are not measured manual lifetimes.
- Whether manual events contain durations longer than 5 minutes is unknown from the supplied catalog.
- Under the provisional automated linker, {n_long} automated events exceed 5 minutes. These durations are linking products and must not be interpreted as independently validated continuous physical events until the temporal/spatial rule is confirmed.
- The current manuscript statement that the lifetime distributions are similar is **not supported** by comparable measurements and should be removed or qualified.

Recommended wording: “Automated event durations are summarized using the stated linking rule. Because the available manual catalog consists of frame-level point annotations without independently curated start and end times, we do not make a quantitative manual–automated lifetime comparison.”
"""
    write_text(diagnostic, "revision_outputs/diagnostics/lifetime_interpretation.md")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
