"""Audit-label, hard-negative, exposure, and summary-table utilities."""

from __future__ import annotations

import collections
import math
import random
from typing import Any, Iterable, Mapping, Sequence

from .utils import RebuttalError


AUDIT_LABELS = {
    "clear_ripple_like", "clear_non_ripple_or_artifact", "ambiguous",
    "duplicate_or_fragment", "insufficient_data",
}

SUMMARY_COLUMNS = [
    "split_repeat", "random_seed", "normalization", "architecture", "negative_set",
    "train_nights", "validation_nights", "test_nights", "train_patches",
    "validation_patches", "test_patches", "patch_precision", "patch_recall",
    "patch_f1", "patch_pr_auc", "brier_score", "expected_calibration_error",
    "challenge_false_positive_rate", "manual_events", "automated_events",
    "matched_events", "manual_only_events", "automated_only_candidates",
    "manual_catalog_recovery", "automated_match_fraction", "usable_observing_hours",
    "automated_only_per_100_hours", "autumn_automated_only_per_100_hours",
    "median_event_duration_minutes", "events_over_45_minutes", "events_over_120_minutes",
    "training_time", "inference_time", "checkpoint_path", "config_path", "status",
]


def ingest_audit_labels(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    records = [dict(row) for row in rows]
    counts = collections.Counter()
    pairs = []
    for index, row in enumerate(records):
        labels = [str(row.get(name, "")).strip() for name in ("reviewer_1_label", "reviewer_2_label")]
        for label in labels:
            if label and label != "NA" and label not in AUDIT_LABELS:
                raise RebuttalError(f"audit row {index} has invalid label {label!r}")
        if all(label and label != "NA" for label in labels):
            pairs.append(tuple(labels)); counts.update(labels)
        consensus = str(row.get("consensus_label", "")).strip()
        if consensus and consensus != "NA" and consensus not in AUDIT_LABELS:
            raise RebuttalError(f"audit row {index} has invalid consensus label {consensus!r}")
    agreement = sum(a == b for a, b in pairs) / len(pairs) if pairs else None
    kappa = None
    if pairs:
        left, right = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
        expected = sum(left[label] / len(pairs) * right[label] / len(pairs) for label in AUDIT_LABELS)
        if expected < 1:
            kappa = (agreement - expected) / (1 - expected)
    consensus = [str(row.get("consensus_label")) for row in records if str(row.get("consensus_label", "")) in AUDIT_LABELS]
    clear = sum(label == "clear_ripple_like" for label in consensus)
    proportion = clear / len(consensus) if consensus else None
    interval = wilson_interval(clear, len(consensus)) if consensus else (None, None)
    return {"row_count": len(records), "paired_reviews": len(pairs), "reviewer_label_counts": dict(counts),
            "percent_agreement": agreement, "cohens_kappa": kappa, "adjudicated_count": len(consensus),
            "estimated_adjudicated_precision": proportion, "precision_ci_low": interval[0], "precision_ci_high": interval[1]}


def wilson_interval(successes: int, count: int, z: float = 1.96) -> tuple[float, float]:
    if not 0 <= successes <= count or count <= 0:
        raise ValueError("invalid binomial counts")
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def select_hard_negatives(
    audit_rows: Iterable[Mapping[str, Any]], *, training_nights: set[str], validation_nights: set[str], test_nights: set[str],
    fraction: float, target_negative_count: int, seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 < fraction <= 1:
        raise ValueError("hard-negative fraction must be in (0, 1]")
    if training_nights & validation_nights or training_nights & test_nights or validation_nights & test_nights:
        raise RebuttalError("night sets overlap")
    rows = [dict(row) for row in audit_rows]
    forbidden = [row for row in rows if row.get("night") in validation_nights | test_nights and row.get("selected_for_training") in {True, "true", "1", 1}]
    if forbidden:
        raise RebuttalError("validation/test candidates cannot enter hard-negative training")
    eligible = [row for row in rows if row.get("night") in training_nights and row.get("consensus_label") == "clear_non_ripple_or_artifact"]
    rng = random.Random(seed); rng.shuffle(eligible)
    requested = min(len(eligible), round(target_negative_count * fraction))
    selected = eligible[:requested]
    # Remaining confirmed examples are an explicitly disjoint challenge set.
    challenge = eligible[requested:]
    selected_ids = {row.get("candidate_id") for row in selected}
    if selected_ids & {row.get("candidate_id") for row in challenge}:
        raise AssertionError("hard-negative challenge set is not disjoint")
    return selected, challenge


def exposure_summary(rows: Iterable[Mapping[str, Any]], *, cadence_minutes: float) -> list[dict[str, Any]]:
    if cadence_minutes <= 0:
        raise ValueError("cadence must be positive")
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for original in rows:
        row = dict(original)
        key = (str(row.get("season", "NA")), str(row.get("month", "NA")), str(row.get("year", "NA")), str(row.get("local_time_bin", "NA")))
        grouped[key].append(row)
    result = []
    for (season, month, year, local_time_bin), items in sorted(grouped.items()):
        valid = [row for row in items if str(row.get("quality_control_status", "valid")) == "valid"]
        excluded = [row for row in items if row not in valid]
        reasons = collections.Counter(str(row.get("exclusion_reason") or row.get("quality_control_status") or "unknown") for row in excluded)
        result.append({"season": season, "month": month, "year": year, "local_time_bin": local_time_bin,
                       "valid_image_count": len(valid), "usable_observing_hours": len(valid) * cadence_minutes / 60,
                       "excluded_image_count": len(excluded), "exclusion_reasons": ";".join(f"{key}:{value}" for key, value in sorted(reasons.items())) or "NA"})
    return result


def normalized_rate(count: int | None, usable_hours: float | None) -> float | None:
    return 100 * count / usable_hours if count is not None and usable_hours not in (None, 0) else None


def summary_row(values: Mapping[str, Any]) -> dict[str, Any]:
    return {column: values.get(column, "NA") for column in SUMMARY_COLUMNS}

