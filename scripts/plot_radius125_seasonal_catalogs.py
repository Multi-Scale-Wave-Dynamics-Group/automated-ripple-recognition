#!/usr/bin/env python3
"""Rebuild legacy seasonal plots from explicit manual/model event catalogs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .manuscript_figure_style import (
        AUTOMATED_ORANGE,
        FIGURE_SIZE,
        OVERLAP_GREEN,
        REFERENCE_BLUE,
        bar_style,
        configure_manuscript_style,
        grouped_bar_width,
        legend_style,
        save_manuscript_figure,
        style_axis,
    )
except ImportError:  # Direct execution: python scripts/plot_radius125_seasonal_catalogs.py
    from manuscript_figure_style import (
        AUTOMATED_ORANGE,
        FIGURE_SIZE,
        OVERLAP_GREEN,
        REFERENCE_BLUE,
        bar_style,
        configure_manuscript_style,
        grouped_bar_width,
        legend_style,
        save_manuscript_figure,
        style_axis,
    )


SEASONS = ("spring", "summer", "autumn", "winter")
SEASON_LABELS = tuple(season.capitalize() for season in SEASONS)
LOCAL_TIMEZONE = ZoneInfo("America/Denver")
MANUAL_COLOR = REFERENCE_BLUE
MODEL_COLOR = AUTOMATED_ORANGE
MATCHED_COLOR = OVERLAP_GREEN


def track_duration_caption(args: argparse.Namespace) -> str:
    """Return manuscript-ready caption text for the track-duration figure."""
    return (
        "Seasonal distributions of provisionally linked track durations for "
        "reference tracks, automated tracks, and reference–automated overlapping "
        "tracks in the same displayed duration bin. Durations are produced by the "
        f"provisional temporal-linking procedure (radius-{args.roi_radius:g}-pixel "
        f"ROI; maximum {args.event_displacement_pixels:g}-pixel displacement "
        f"between consecutive frames; maximum gap {args.maximum_link_gap_seconds:g} "
        "s) and are not independently verified physical event lifetimes. Results "
        "are conditional on the selected manually positive validation cohort. "
        "Counts are descriptive track counts and are not exposure-normalized "
        "seasonal occurrence rates."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual-events", type=Path, required=True)
    parser.add_argument("--model-events", type=Path, required=True)
    parser.add_argument("--event-matches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roi-radius", type=float, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--event-displacement-pixels", type=float, required=True)
    parser.add_argument("--maximum-link-gap-seconds", type=float, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_style() -> None:
    configure_manuscript_style()


def read_events(path: Path, catalog: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "event_id", "start_time", "end_time", "duration_minutes",
        "number_frames", "centroid_track", "season",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{catalog} catalog lacks columns: {sorted(missing)}")
    frame = frame.copy()
    frame["season"] = frame["season"].str.lower()
    unknown = sorted(set(frame["season"]) - set(SEASONS))
    if unknown:
        raise ValueError(f"{catalog} catalog has unknown seasons: {unknown}")
    frame["start_time"] = pd.to_datetime(frame["start_time"], utc=True)
    frame["end_time"] = pd.to_datetime(frame["end_time"], utc=True)
    frame["duration_minutes"] = pd.to_numeric(frame["duration_minutes"])
    frame["number_frames"] = pd.to_numeric(frame["number_frames"]).astype(int)
    if frame["event_id"].duplicated().any():
        raise ValueError(f"{catalog} catalog contains duplicate event IDs")
    return frame


def seasonal_counts(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("season").size()
    return np.asarray([int(counts.get(season, 0)) for season in SEASONS])


def save_figure(figure: plt.Figure, output: Path, stem: str) -> None:
    save_manuscript_figure(figure, output, stem)
    plt.close(figure)


def plot_total(
    manual: pd.DataFrame, model: pd.DataFrame, output: Path, args: argparse.Namespace
) -> pd.DataFrame:
    manual_counts = seasonal_counts(manual)
    model_counts = seasonal_counts(model)
    x = np.arange(len(SEASONS))
    width = 0.36
    figure, axis = plt.subplots(figsize=(10, 7.5), constrained_layout=True)
    manual_bars = axis.bar(
        x - width / 2, manual_counts, width, color=MANUAL_COLOR,
        label="Manual-positive events"
    )
    model_bars = axis.bar(
        x + width / 2, model_counts, width, color=MODEL_COLOR,
        label="Model-positive events"
    )
    axis.bar_label(manual_bars, fmt="%d", padding=3, fontsize=18)
    axis.bar_label(model_bars, fmt="%d", padding=3, fontsize=18)
    axis.set_xticks(x, SEASON_LABELS)
    axis.set_ylabel("Number of unique event tracks")
    axis.set_ylim(0, 1.25 * max(np.r_[manual_counts, model_counts]))
    axis.set_title(
        f"Seasonal unique-event counts (radius-{args.roi_radius:g} ROI)\n"
        f"score > {args.threshold:g}; ≤{args.event_displacement_pixels:g}-pixel "
        "consecutive-frame linking",
        fontsize=20,
    )
    axis.legend(loc="upper left", frameon=True)
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, output, "ripple_seasonal_total_2003_2004")
    return pd.DataFrame(
        {
            "season": SEASONS,
            "manual_positive_events": manual_counts,
            "model_positive_events": model_counts,
        }
    )


def plot_lifetime(
    manual: pd.DataFrame, model: pd.DataFrame, matches: pd.DataFrame,
    output: Path, args: argparse.Namespace
) -> tuple[pd.DataFrame, pd.DataFrame]:
    edges = [0, 5, 10, 20]
    labels = ["0–5", "5–10", "10–20"]

    def table(frame: pd.DataFrame) -> pd.DataFrame:
        bins = pd.cut(
            frame["duration_minutes"], edges, labels=labels, include_lowest=True,
            right=True,
        )
        counts = frame.assign(lifetime_bin=bins).groupby(
            ["season", "lifetime_bin"], observed=False
        ).size().unstack(fill_value=0)
        return counts.reindex(index=SEASONS, columns=labels, fill_value=0)

    manual_table = table(manual)
    model_table = table(model)
    manual_binned = manual.assign(
        manual_lifetime_bin=pd.cut(
            manual["duration_minutes"], edges, labels=labels,
            include_lowest=True, right=True,
        )
    )[["event_id", "duration_minutes", "manual_lifetime_bin"]]
    model_binned = model.assign(
        model_lifetime_bin=pd.cut(
            model["duration_minutes"], edges, labels=labels,
            include_lowest=True, right=True,
        )
    )[["event_id", "duration_minutes", "model_lifetime_bin"]]
    matched_details = (
        matches.merge(
            manual_binned, left_on="manual_event_id", right_on="event_id",
            how="left", validate="one_to_one",
        )
        .drop(columns="event_id")
        .rename(columns={"duration_minutes": "manual_duration_minutes"})
        .merge(
            model_binned, left_on="model_event_id", right_on="event_id",
            how="left", validate="one_to_one",
        )
        .drop(columns="event_id")
        .rename(columns={"duration_minutes": "model_duration_minutes"})
    )
    matched_details["same_lifetime_bin"] = (
        matched_details["manual_lifetime_bin"].notna()
        & matched_details["model_lifetime_bin"].notna()
        & (
            matched_details["manual_lifetime_bin"].astype(str)
            == matched_details["model_lifetime_bin"].astype(str)
        )
    )
    same_bin_matches = matched_details.loc[matched_details["same_lifetime_bin"]]
    matched_table = (
        same_bin_matches.groupby(
            ["season", "manual_lifetime_bin"], observed=False
        ).size().unstack(fill_value=0)
        .reindex(index=SEASONS, columns=labels, fill_value=0)
    )
    figure, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE)
    x = np.arange(len(labels))
    width = grouped_bar_width(3)
    legend_handles = None
    legend_labels = None
    for axis, season, season_label in zip(axes.ravel(), SEASONS, SEASON_LABELS):
        axis.bar(
            x - width, manual_table.loc[season], width,
            color=MANUAL_COLOR, label="Reference tracks", **bar_style()
        )
        axis.bar(
            x, model_table.loc[season], width,
            color=MODEL_COLOR, label="Automated tracks", **bar_style()
        )
        axis.bar(
            x + width, matched_table.loc[season], width,
            color=MATCHED_COLOR,
            label="Reference–automated overlapping tracks",
            **bar_style(),
        )
        axis.set_xticks(x, labels)
        axis.set_xlabel("Track duration (min)")
        axis.set_ylabel("Number of provisionally linked tracks")
        axis.set_title(season_label)
        style_axis(axis)
        if legend_handles is None:
            legend_handles, legend_labels = axis.get_legend_handles_labels()
    figure.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=3,
        columnspacing=1.4,
        **legend_style(),
    )
    figure.suptitle(
        "Seasonal distributions of provisionally linked track durations",
        y=0.985,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.875), h_pad=3.0, w_pad=1.5)
    save_figure(figure, output, "ripple_seasonal_lifetime_2003_2004")
    rows = []
    for season in SEASONS:
        for label in labels:
            rows.append(
                {
                    "season": season,
                    "lifetime_bin_minutes": label,
                    "manual_positive_events": int(manual_table.loc[season, label]),
                    "model_positive_events": int(model_table.loc[season, label]),
                    "one_to_one_matched_events": int(
                        matched_table.loc[season, label]
                    ),
                }
            )
    return pd.DataFrame(rows), matched_details


def plot_local_time(
    manual: pd.DataFrame, model: pd.DataFrame, matches: pd.DataFrame,
    output: Path, args: argparse.Namespace
) -> pd.DataFrame:
    hours = [17, 18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6]
    manual = manual.assign(local_hour=manual["start_time"].dt.tz_convert(LOCAL_TIMEZONE).dt.hour)
    model = model.assign(local_hour=model["start_time"].dt.tz_convert(LOCAL_TIMEZONE).dt.hour)
    matched_manual = manual.loc[
        manual["event_id"].isin(matches["manual_event_id"])
    ]
    figure, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    x = np.arange(len(hours))
    width = 0.25
    rows = []
    for axis, season, season_label in zip(axes.ravel(), SEASONS, SEASON_LABELS):
        manual_counts = manual.loc[manual["season"] == season, "local_hour"].value_counts()
        model_counts = model.loc[model["season"] == season, "local_hour"].value_counts()
        matched_counts = matched_manual.loc[
            matched_manual["season"] == season, "local_hour"
        ].value_counts()
        manual_values = np.asarray([int(manual_counts.get(hour, 0)) for hour in hours])
        model_values = np.asarray([int(model_counts.get(hour, 0)) for hour in hours])
        matched_values = np.asarray(
            [int(matched_counts.get(hour, 0)) for hour in hours]
        )
        axis.bar(
            x - width, manual_values, width, color=MANUAL_COLOR,
            label="Manual-positive events"
        )
        axis.bar(
            x, model_values, width, color=MODEL_COLOR,
            label="Model-positive events"
        )
        axis.bar(
            x + width, matched_values, width, color=MATCHED_COLOR,
            label="One-to-one matched events"
        )
        axis.set_xticks(x, hours, rotation=45)
        axis.set_xlabel("Local-time hour (America/Denver)")
        axis.set_ylabel("Number of unique event tracks")
        axis.set_title(season_label, fontsize=20)
        axis.grid(axis="y", alpha=0.25)
        for hour, manual_count, model_count, matched_count in zip(
            hours, manual_values, model_values, matched_values
        ):
            rows.append(
                {
                    "season": season,
                    "local_hour": hour,
                    "manual_positive_events": manual_count,
                    "model_positive_events": model_count,
                    "one_to_one_matched_events": matched_count,
                }
            )
    axes[0, 0].legend(loc="upper right")
    figure.suptitle(
        f"Seasonal event-start local-time distributions (radius-{args.roi_radius:g} ROI)",
        fontsize=20,
    )
    save_figure(figure, output, "ripple_seasonal_lt_2003_2004")
    return pd.DataFrame(rows)


def read_event_matches(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"season", "manual_event_id", "model_event_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Event-match catalog lacks columns: {sorted(missing)}")
    frame = frame.copy()
    frame["season"] = frame["season"].str.lower()
    if frame["manual_event_id"].duplicated().any():
        raise ValueError("Event-match catalog reuses a manual event")
    if frame["model_event_id"].duplicated().any():
        raise ValueError("Event-match catalog reuses a model event")
    return frame


def track_by_timestamp(serialized_track: str) -> dict[pd.Timestamp, tuple[float, float]]:
    return {
        pd.Timestamp(member[0]): (float(member[1]), float(member[2]))
        for member in json.loads(serialized_track)
    }


def paired_direction_records(
    manual: pd.DataFrame, model: pd.DataFrame, matches: pd.DataFrame
) -> pd.DataFrame:
    """Directions for one-to-one event pairs over identical shared timestamps."""
    manual_lookup = manual.set_index("event_id")
    model_lookup = model.set_index("event_id")
    rows = []
    for match in matches.itertuples(index=False):
        if match.manual_event_id not in manual_lookup.index:
            raise ValueError(f"Unknown matched manual event: {match.manual_event_id}")
        if match.model_event_id not in model_lookup.index:
            raise ValueError(f"Unknown matched model event: {match.model_event_id}")
        manual_row = manual_lookup.loc[match.manual_event_id]
        model_row = model_lookup.loc[match.model_event_id]
        manual_track = track_by_timestamp(manual_row["centroid_track"])
        model_track = track_by_timestamp(model_row["centroid_track"])
        shared = sorted(set(manual_track) & set(model_track))
        if len(shared) < 2:
            continue
        first, last = shared[0], shared[-1]
        manual_dx = manual_track[last][0] - manual_track[first][0]
        manual_dy_up = -(manual_track[last][1] - manual_track[first][1])
        model_dx = model_track[last][0] - model_track[first][0]
        model_dy_up = -(model_track[last][1] - model_track[first][1])
        manual_distance = float(np.hypot(manual_dx, manual_dy_up))
        model_distance = float(np.hypot(model_dx, model_dy_up))
        if manual_distance == 0 or model_distance == 0:
            continue
        manual_angle = float(
            (np.degrees(np.arctan2(manual_dx, manual_dy_up)) + 360) % 360
        )
        model_angle = float(
            (np.degrees(np.arctan2(model_dx, model_dy_up)) + 360) % 360
        )
        angular_difference = abs(manual_angle - model_angle)
        angular_difference = min(angular_difference, 360 - angular_difference)
        rows.append(
            {
                "season": match.season,
                "manual_event_id": match.manual_event_id,
                "model_event_id": match.model_event_id,
                "number_shared_timestamps": len(shared),
                "shared_start_time": first.isoformat(),
                "shared_end_time": last.isoformat(),
                "manual_displacement_pixels": manual_distance,
                "model_displacement_pixels": model_distance,
                "manual_angle_degrees_from_image_up_clockwise": manual_angle,
                "model_angle_degrees_from_image_up_clockwise": model_angle,
                "absolute_angular_difference_degrees": angular_difference,
            }
        )
    return pd.DataFrame(rows)


def plot_direction(
    manual: pd.DataFrame, model: pd.DataFrame, matches: pd.DataFrame,
    output: Path, args: argparse.Namespace
) -> tuple[pd.DataFrame, pd.DataFrame]:
    paired = paired_direction_records(manual, model, matches)
    bins = np.arange(0, 361, 30)
    centers = bins[:-1]
    figure, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    rows = []
    for axis, season, season_label in zip(axes.ravel(), SEASONS, SEASON_LABELS):
        season_pairs = paired.loc[paired["season"] == season]
        manual_values = season_pairs[
            "manual_angle_degrees_from_image_up_clockwise"
        ].to_numpy()
        model_values = season_pairs[
            "model_angle_degrees_from_image_up_clockwise"
        ].to_numpy()
        manual_hist, _ = np.histogram(manual_values, bins=bins)
        model_hist, _ = np.histogram(model_values, bins=bins)
        manual_pct = 100 * manual_hist / manual_hist.sum() if manual_hist.sum() else manual_hist
        model_pct = 100 * model_hist / model_hist.sum() if model_hist.sum() else model_hist
        bar_width = 12
        axis.bar(
            centers - bar_width / 2, manual_pct, width=bar_width,
            color=MANUAL_COLOR, label="Matched manual trajectories"
        )
        axis.bar(
            centers + bar_width / 2, model_pct, width=bar_width,
            color=MODEL_COLOR, label="Matched model trajectories"
        )
        axis.set_xticks(
            [0, 90, 180, 270], ["Image up", "Image right", "Image down", "Image left"]
        )
        axis.set_xlim(-15, 360)
        axis.set_ylabel("Percentage of matched event pairs")
        axis.set_xlabel("Shared-interval image-plane movement direction")
        axis.set_title(
            f"{season_label} (matched pairs n={len(season_pairs)})",
            fontsize=20,
        )
        axis.grid(axis="y", alpha=0.25)
        for direction, manual_count, model_count in zip(
            centers, manual_hist, model_hist
        ):
            rows.append(
                {
                    "season": season,
                    "direction_bin_degrees_from_image_up_clockwise": direction,
                    "matched_manual_events": int(manual_count),
                    "matched_model_events": int(model_count),
                }
            )
    axes[0, 0].legend(loc="upper right")
    figure.suptitle(
        f"Seasonal directions of one-to-one matched event pairs "
        f"(radius-{args.roi_radius:g} ROI)",
        fontsize=20,
    )
    save_figure(figure, output, "ripple_seasonal_direction_2003_2004")
    return pd.DataFrame(rows), paired


def main() -> None:
    args = parse_args()
    configure_style()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manual = read_events(args.manual_events, "manual")
    model = read_events(args.model_events, "model")
    matches = read_event_matches(args.event_matches)

    total = plot_total(manual, model, output, args)
    lifetime, matched_lifetime = plot_lifetime(
        manual, model, matches, output, args
    )
    local_time = plot_local_time(manual, model, matches, output, args)
    direction, paired_direction = plot_direction(manual, model, matches, output, args)
    total.to_csv(output / "seasonal_event_counts_radius125.csv", index=False)
    lifetime.to_csv(output / "seasonal_lifetime_counts_radius125.csv", index=False)
    matched_lifetime.to_csv(
        output / "matched_event_lifetime_details_radius125.csv", index=False
    )
    local_time.to_csv(output / "seasonal_local_time_counts_radius125.csv", index=False)
    direction.to_csv(output / "seasonal_direction_counts_radius125.csv", index=False)
    paired_direction.to_csv(
        output / "paired_event_direction_details_radius125.csv", index=False
    )
    (output / "ripple_seasonal_track_duration_caption.txt").write_text(
        track_duration_caption(args) + "\n"
    )

    summary = {
        "status": "PASS",
        "scope": "selected manually positive validation cohort; not full-archive occurrence",
        "configuration": {
            "roi_radius_pixels": args.roi_radius,
            "score_rule": f"interpolated Hamming-smoothed model score > {args.threshold:g}",
            "minimum_preclip_component_area_pixels": 100,
            "maximum_preclip_component_eccentricity": 0.95,
            "event_linking": {
                "maximum_centroid_displacement_pixels": args.event_displacement_pixels,
                "maximum_link_gap_seconds": args.maximum_link_gap_seconds,
                "consecutive_frames_required": True,
                "same_observing_night_required": True,
            },
        },
        "catalog_counts": {
            "manual_unique_events": len(manual),
            "model_unique_events": len(model),
            "manual_multiframe_events": int((manual["number_frames"] > 1).sum()),
            "model_multiframe_events": int((model["number_frames"] > 1).sum()),
            "direction_comparable_one_to_one_pairs": len(paired_direction),
            "direction_comparable_pairs_by_season": {
                season: int((paired_direction["season"] == season).sum())
                for season in SEASONS
            },
        },
        "inputs": {
            "manual_events": {
                "path": str(args.manual_events.resolve()),
                "sha256": sha256(args.manual_events),
            },
            "model_events": {
                "path": str(args.model_events.resolve()),
                "sha256": sha256(args.model_events),
            },
            "one_to_one_event_matches": {
                "path": str(args.event_matches.resolve()),
                "sha256": sha256(args.event_matches),
            },
        },
        "notes": [
            "Model-positive tracks remain candidates unless manually adjudicated.",
            "A single-frame event is assigned the nominal two-minute cadence duration by the event linker.",
            "Direction includes only one-to-one matched manual/model event pairs with at least two shared timestamps and nonzero displacement for both tracks.",
            "Manual and model directions are calculated over the identical first and last shared timestamps of each retained pair.",
            "Direction labels are image up/right/down/left; no geographic north/east/south/west interpretation is made without camera-orientation calibration.",
            "Local time is America/Denver with timezone-aware conversion from UTC.",
            "Green track-duration bars are the categorical intersection: one-to-one spatially overlapping track pairs for which both durations fall in the displayed bin.",
            "Overlapping pairs whose reference and automated track durations fall in different bins are retained in matched_event_lifetime_details_radius125.csv but are not shown as a green same-bin intersection.",
            "Green local-time bars count one-to-one event pairs once using the matched manual event's start hour as the reference.",
        ],
    }
    (output / "radius125_seasonal_plot_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    readme = f"""# Radius-{args.roi_radius:g} seasonal plots

These plots use the explicit manual and model event catalogs produced with a strict model-score threshold greater than {args.threshold:g}, a radius-{args.roi_radius:g} ROI, minimum pre-clipping component area of 100 pixels, maximum eccentricity of 0.95, and event linking limited to {args.event_displacement_pixels:g} pixels between consecutive frames (maximum gap {args.maximum_link_gap_seconds:g} s, same observing night).

The analysis is conditional on the selected manually positive validation cohort and does not estimate full-archive seasonal occurrence. Model-positive events are unadjudicated candidates rather than automatically confirmed ripples.

- `ripple_seasonal_total_2003_2004.*`: unique event counts by season.
- `ripple_seasonal_lifetime_2003_2004.*`: distributions of provisionally linked track durations. Green bars show the categorical intersection: one-to-one spatially overlapping reference–automated track pairs whose durations are in the same displayed bin. The legacy filename is retained for workflow compatibility.
- `ripple_seasonal_track_duration_caption.txt`: manuscript-ready caption clarifying the provisional-linking, validation-cohort, and non-exposure-normalized scope.
- `matched_event_lifetime_details_radius125.csv`: reference/automated track durations and bins for every one-to-one spatially overlapping pair, including pairs falling in different bins; the legacy filename is retained for workflow compatibility.
- `ripple_seasonal_lt_2003_2004.*`: event-start local-time distributions. Green bars count one-to-one pairs by the matched manual event's local start hour.
- `ripple_seasonal_direction_2003_2004.*`: image-plane direction distributions restricted to one-to-one matched manual/model event pairs. Both directions use the same first and last shared timestamps; pairs require at least two shared timestamps and nonzero displacement in both tracks. Directions are measured clockwise from image up and are not geographic compass bearings.
- `paired_event_direction_details_radius125.csv`: matched-pair directions, shared intervals, displacements, and angular differences used in the direction plot.
- `seasonal_*_counts_radius125.csv`: plotted source values.
- `radius125_seasonal_plot_summary.json`: criteria, provenance, and validation summary.
"""
    (output / "README.md").write_text(readme)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
