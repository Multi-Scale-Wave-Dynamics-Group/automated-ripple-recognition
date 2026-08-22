#!/usr/bin/env python3
"""Build provisional events and export event/daily agreement metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from event_matching import (
    cluster_detections_if_needed,
    compute_event_metrics,
    load_catalog,
    match_events,
    standardize_catalog,
    summarize_events,
)
from revision_utils import DEFAULT_CONFIG, ROOT, finite_pearson, latex_table, load_config, resolve_path, write_csv, write_text


def _load_available(config: dict, manual_path: str | None, automated_path: str | None) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    manual = resolve_path(manual_path or config["paths"].get("manual_catalog"))
    automated = resolve_path(automated_path or config["paths"].get("automated_catalog"))
    if manual and automated:
        return standardize_catalog(load_catalog(manual), "manual"), standardize_catalog(load_catalog(automated), "model"), "configured catalogs"
    candidate = resolve_path(config["paths"].get("automated_catalog_candidate"))
    if candidate is None or not candidate.exists():
        raise FileNotFoundError("no confirmed catalogs and derived combined catalog is unavailable")
    combined = standardize_catalog(load_catalog(candidate))
    return combined[combined.source == "manual"].copy(), combined[combined.source == "model"].copy(), f"provisional split of {candidate.relative_to(ROOT)}"


def _daily_counts(manual_events: pd.DataFrame, model_events: pd.DataFrame) -> pd.DataFrame:
    manual = manual_events.assign(date=pd.to_datetime(manual_events.start_time).dt.date).groupby("date").size().rename("manual_count")
    model = model_events.assign(date=pd.to_datetime(model_events.start_time).dt.date).groupby("date").size().rename("automated_count")
    if len(manual.index.union(model.index)) == 0:
        return pd.DataFrame(columns=["date", "manual_count", "automated_count", "difference"])
    full_dates = pd.date_range(min(manual.index.min(), model.index.min()), max(manual.index.max(), model.index.max()), freq="D").date
    daily = pd.concat([manual, model], axis=1).reindex(full_dates).fillna(0).astype(int)
    daily.index.name = "date"
    daily["difference"] = daily.automated_count - daily.manual_count
    return daily.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--manual")
    parser.add_argument("--automated")
    args = parser.parse_args()
    config = load_config(args.config)
    manual_detections, model_detections, provenance = _load_available(config, args.manual, args.automated)
    manual_linked = cluster_detections_if_needed(manual_detections, config)
    model_linked = cluster_detections_if_needed(model_detections, config)
    cadence = float(config["event_matching"]["cadence_minutes"])
    manual_events = summarize_events(manual_linked, cadence)
    model_events = summarize_events(model_linked, cadence)
    matches = match_events(manual_events, model_events, config)
    metric = compute_event_metrics(matches, manual_events, model_events)
    daily = _daily_counts(manual_events, model_events)
    r, p, n = finite_pearson(daily.manual_count, daily.automated_count)
    metric.update({
        "daily_pearson_r": r,
        "daily_pearson_p": p,
        "daily_valid_points": n,
        "daily_mean_absolute_difference": float(daily.difference.abs().mean()),
        "daily_root_mean_square_difference": float(np.sqrt(np.mean(daily.difference.astype(float) ** 2))),
        "definition_status": "provisional_needs_author_confirmation",
    })
    matched_manual = set(matches.manual_event_id) if len(matches) else set()
    matched_model = set(matches.model_event_id) if len(matches) else set()
    manual_only = manual_events[~manual_events.event_id.isin(matched_manual)].copy()
    model_only = model_events[~model_events.event_id.isin(matched_model)].copy()
    write_csv(pd.DataFrame([metric]), "revision_outputs/metrics/event_metrics.csv")
    write_csv(matches, "revision_outputs/metrics/event_matches.csv")
    write_csv(model_only, "revision_outputs/metrics/model_only_events.csv")
    write_csv(manual_only, "revision_outputs/metrics/manual_only_events.csv")
    write_csv(daily, "revision_outputs/metrics/daily_counts.csv")
    correlation = pd.DataFrame([{
        "pearson_r": r,
        "p_value": p,
        "n_valid_daily_points": n,
        "date_start": daily.date.min() if len(daily) else np.nan,
        "date_end": daily.date.max() if len(daily) else np.nan,
        "missing_day_handling": "calendar-complete range; missing catalog days filled with zero for both series",
        "definition_status": "provisional_needs_author_confirmation",
    }])
    write_csv(correlation, "revision_outputs/metrics/daily_correlation.csv")
    write_csv(manual_events, "revision_outputs/source_data/standardized_manual_events.csv")
    write_csv(model_events, "revision_outputs/source_data/standardized_automated_events.csv")
    write_csv(manual_linked, "revision_outputs/source_data/standardized_manual_detections.csv")
    write_csv(model_linked, "revision_outputs/source_data/standardized_automated_detections.csv")
    write_text(latex_table(pd.DataFrame([metric]).drop(columns=["definition_status"]), "Provisional event-level comparison metrics.", "tab:event_metrics"), "revision_outputs/tables/table_event_metrics.tex")
    options = config["event_matching"]
    definition = f"""# Event matching definition

Status: **provisional; needs author confirmation**  
Input provenance: {provenance}

## Detection-to-event linking

Manual and automated frame detections are linked separately. In chronological order, each detection is assigned to the nearest active track whose most recent detection is no more than `{options['max_frame_gap']}` frame(s), or `{float(options['max_frame_gap']) * float(options['cadence_minutes']):g}` minutes, earlier and whose centroid is within `{options['merge_distance_pixels']}` pixels. Each track accepts at most one detection per timestamp. If no track meets both rules, a new event starts.

This is a transparent implementation of the manuscript's consecutive-frame and 8-pixel wording, but it was not found in the legacy code and must be confirmed.

## Manual-to-automated event matching

Candidate events must overlap in time because `temporal_tolerance_minutes` is unresolved and provisionally treated as zero. Event mean centroids must be within `{options.get('inferred_existing_same_frame_distance_pixels')}` pixels, inferred from the legacy same-frame Hungarian matcher. Candidate pairs are assigned one-to-one by minimum centroid distance using the Hungarian algorithm. No kilometer or IoU rule is applied because those configuration values are null.

## Formulas

- Event recovery rate = matched manual events / total manual events.
- Automated agreement with manual catalog = matched automated events / total automated events.
- Relative count bias = (automated events - manual events) / manual events.

The stored legacy frame matcher instead performs same-image one-to-one assignment within 20 pixels and does not establish the manuscript's approximately 650 event overlaps. Results in `event_metrics.csv` must remain labeled provisional until the author confirms the event definition and authoritative catalogs.
"""
    write_text(definition, "revision_outputs/diagnostics/event_matching_definition.md")
    print(pd.DataFrame([metric]).to_string(index=False))


if __name__ == "__main__":
    main()
