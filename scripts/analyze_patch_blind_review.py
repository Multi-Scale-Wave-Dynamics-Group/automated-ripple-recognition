#!/usr/bin/env python3
"""Validate, decode, and summarize a completed blind patch-review form."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable


MORPHOLOGY = {
    "clear_ripple_like",
    "ambiguous",
    "non_ripple_or_artifact",
    "insufficient_information",
}
CONFIDENCE = {"high", "medium", "low"}
TERNARY = {"yes", "no", "uncertain"}
SEASON_ORDER = ["spring", "summer", "autumn", "winter"]
GUI_PRESETS = {
    "clear_ripple_like": ("medium", "yes", "yes", "not_applicable"),
    "ambiguous": ("low", "uncertain", "uncertain", "uncertain"),
    "non_ripple_or_artifact": ("medium", "no", "no", "uncertain"),
    "insufficient_information": ("low", "uncertain", "uncertain", "uncertain"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    values = list(rows)
    fields = list(values[0]) if values else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def season(timestamp: str) -> str:
    month = int(timestamp[5:7])
    if month in (12, 1, 2):
        return "winter"
    if month <= 5:
        return "spring"
    if month <= 8:
        return "summer"
    return "autumn"


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return math.nan, math.nan
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def percentile(values: list[float], probability: float) -> float:
    values = sorted(values)
    if not values:
        return math.nan
    position = probability * (len(values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def resolved_clear_fraction(rows: list[dict[str, str]]) -> float | None:
    resolved = [
        row for row in rows
        if row["morphology_label"] in {"clear_ripple_like", "non_ripple_or_artifact"}
    ]
    if not resolved:
        return None
    return sum(row["morphology_label"] == "clear_ripple_like" for row in resolved) / len(resolved)


def cluster_bootstrap(
    rows: list[dict[str, str]],
    statistic: Callable[[list[dict[str, str]]], float | None],
    *,
    seed: int,
    repetitions: int,
) -> tuple[float, float, int]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["observing_night"]].append(row)
    nights = sorted(grouped)
    rng = random.Random(seed)
    estimates = []
    for _ in range(repetitions):
        sample = []
        for night in rng.choices(nights, k=len(nights)):
            sample.extend(grouped[night])
        estimate = statistic(sample)
        if estimate is not None and math.isfinite(estimate):
            estimates.append(estimate)
    return percentile(estimates, 0.025), percentile(estimates, 0.975), len(estimates)


def cluster_bootstrap_group_difference(
    rows: list[dict[str, str]], *, seed: int, repetitions: int
) -> tuple[float, float, int]:
    """Bootstrap model-only minus manual-missed resolved clear fractions by night."""
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["observing_night"]].append(row)
    nights = sorted(grouped)
    rng = random.Random(seed)
    differences = []
    for _ in range(repetitions):
        sample = []
        for night in rng.choices(nights, k=len(nights)):
            sample.extend(grouped[night])
        manual = [row for row in sample if row["folder"] == "manual_ripple_model_missed"]
        model = [row for row in sample if row["folder"] == "model_only_manual_unmarked"]
        manual_fraction = resolved_clear_fraction(manual)
        model_fraction = resolved_clear_fraction(model)
        if manual_fraction is not None and model_fraction is not None:
            differences.append(model_fraction - manual_fraction)
    return percentile(differences, 0.025), percentile(differences, 0.975), len(differences)


def summarize(
    rows: list[dict[str, str]], *, seed: int, repetitions: int
) -> dict[str, Any]:
    counts = Counter(row["morphology_label"] for row in rows)
    total = len(rows)
    evaluable = total - counts["insufficient_information"]
    resolved = counts["clear_ripple_like"] + counts["non_ripple_or_artifact"]
    clear_resolved = counts["clear_ripple_like"] / resolved if resolved else math.nan
    low, high = wilson(counts["clear_ripple_like"], resolved)
    cluster_low, cluster_high, valid_bootstraps = cluster_bootstrap(
        rows, resolved_clear_fraction, seed=seed, repetitions=repetitions
    )
    return {
        "total": total,
        "unique_frames": len({row["frame_id"] for row in rows}),
        "unique_observing_nights": len({row["observing_night"] for row in rows}),
        "clear_ripple_like": counts["clear_ripple_like"],
        "ambiguous": counts["ambiguous"],
        "non_ripple_or_artifact": counts["non_ripple_or_artifact"],
        "insufficient_information": counts["insufficient_information"],
        "clear_fraction_all": counts["clear_ripple_like"] / total if total else math.nan,
        "ambiguous_fraction_all": counts["ambiguous"] / total if total else math.nan,
        "artifact_fraction_all": counts["non_ripple_or_artifact"] / total if total else math.nan,
        "evaluable_count": evaluable,
        "ambiguous_lower_clear_fraction_evaluable": (
            counts["clear_ripple_like"] / evaluable if evaluable else math.nan
        ),
        "ambiguous_upper_clear_fraction_evaluable": (
            (counts["clear_ripple_like"] + counts["ambiguous"]) / evaluable
            if evaluable else math.nan
        ),
        "resolved_binary_count": resolved,
        "clear_fraction_resolved": clear_resolved,
        "clear_fraction_resolved_wilson95_low": low,
        "clear_fraction_resolved_wilson95_high": high,
        "clear_fraction_resolved_night_cluster_bootstrap95_low": cluster_low,
        "clear_fraction_resolved_night_cluster_bootstrap95_high": cluster_high,
        "cluster_bootstrap_valid_repetitions": valid_bootstraps,
    }


def validate_and_join(
    labels: list[dict[str, str]], key: list[dict[str, str]]
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    expected = {row["blind_id"] for row in key}
    label_ids = [row.get("blind_id", "") for row in labels]
    failures = []
    if len(label_ids) != len(set(label_ids)):
        failures.append("duplicate blind IDs in completed form")
    if set(label_ids) != expected:
        failures.append(
            f"ID mismatch: missing={len(expected-set(label_ids))}, unknown={len(set(label_ids)-expected)}"
        )
    for index, row in enumerate(labels, 2):
        if row.get("reviewer_id") != "A":
            failures.append(f"row {index}: reviewer_id is not A")
        if row.get("morphology_label") not in MORPHOLOGY:
            failures.append(f"row {index}: invalid morphology_label")
        if row.get("confidence") not in CONFIDENCE:
            failures.append(f"row {index}: invalid confidence")
        for field in ("at_least_two_parallel_bands", "spatially_coherent_structure"):
            if row.get(field) not in TERNARY:
                failures.append(f"row {index}: invalid {field}")
    if failures:
        raise ValueError("completed-form validation failed:\n" + "\n".join(failures[:30]))

    by_id = {row["blind_id"]: row for row in key}
    joined = []
    for label in labels:
        private = by_id[label["blind_id"]]
        joined.append(
            {
                **private,
                "reviewer_id": label["reviewer_id"],
                "morphology_label": label["morphology_label"],
                "confidence": label["confidence"],
                "at_least_two_parallel_bands": label["at_least_two_parallel_bands"],
                "spatially_coherent_structure": label["spatially_coherent_structure"],
                "artifact_subtype_review": label["artifact_subtype"],
                "insufficient_information_reason": label["insufficient_information_reason"],
                "review_comments": label["comments"],
                "season": season(private["timestamp"]),
            }
        )
    return joined, {
        "status": "PASS",
        "completed_rows": len(labels),
        "unique_blind_ids": len(set(label_ids)),
        "all_expected_ids_present": set(label_ids) == expected,
        "all_primary_and_required_secondary_fields_valid": True,
    }


def score_bin(row: dict[str, str]) -> str:
    score = float(row["raw_window_ripple_score"])
    if score < 0.995:
        return "0.990_to_<0.995"
    if score < 0.999:
        return "0.995_to_<0.999"
    return "0.999_to_1.000"


def pct(value: float) -> str:
    return "NA" if not math.isfinite(value) else f"{100 * value:.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--labels", type=Path,
        default=Path(
            "reviewer1_response/patch_blind_review/public_review/"
            "reviewer_A_patch_labels_completed.csv"
        ),
    )
    parser.add_argument(
        "--key", type=Path,
        default=Path(
            "reviewer1_response/patch_blind_review/private_key_DO_NOT_SHARE/"
            "blind_decoding_key.csv"
        ),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("reviewer1_response/patch_blind_review/evaluation_reviewer_A"),
    )
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    args = parser.parse_args()

    labels = args.labels.resolve()
    key_path = args.key.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    label_rows = read_csv(labels)
    key_rows = read_csv(key_path)
    joined, validation = validate_and_join(label_rows, key_rows)
    preset_matches = sum(
        (
            row["confidence"],
            row["at_least_two_parallel_bands"],
            row["spatially_coherent_structure"],
            row["artifact_subtype_review"],
        ) == GUI_PRESETS[row["morphology_label"]]
        for row in joined
    )
    validation["rows_matching_gui_secondary_field_presets"] = preset_matches
    validation["secondary_fields_independently_informative"] = (
        preset_matches != len(joined)
    )

    groups = {
        "manual_ripple_model_missed": [
            row for row in joined if row["folder"] == "manual_ripple_model_missed"
        ],
        "model_only_manual_unmarked": [
            row for row in joined if row["folder"] == "model_only_manual_unmarked"
        ],
    }
    summaries = []
    for offset, (name, rows) in enumerate(groups.items()):
        summaries.append(
            {"group": name, **summarize(
                rows, seed=args.seed + offset, repetitions=args.bootstrap_repetitions
            )}
        )

    seasonal = []
    for group, rows in groups.items():
        for value in SEASON_ORDER:
            subset = [row for row in rows if row["season"] == value]
            counts = Counter(row["morphology_label"] for row in subset)
            resolved = counts["clear_ripple_like"] + counts["non_ripple_or_artifact"]
            seasonal.append(
                {
                    "group": group,
                    "season": value,
                    "total": len(subset),
                    "clear_ripple_like": counts["clear_ripple_like"],
                    "ambiguous": counts["ambiguous"],
                    "non_ripple_or_artifact": counts["non_ripple_or_artifact"],
                    "insufficient_information": counts["insufficient_information"],
                    "resolved_binary_count": resolved,
                    "clear_fraction_resolved": (
                        counts["clear_ripple_like"] / resolved if resolved else math.nan
                    ),
                }
            )

    score_rows = []
    model_only = groups["model_only_manual_unmarked"]
    for bin_name in ("0.990_to_<0.995", "0.995_to_<0.999", "0.999_to_1.000"):
        subset = [row for row in model_only if score_bin(row) == bin_name]
        counts = Counter(row["morphology_label"] for row in subset)
        resolved = counts["clear_ripple_like"] + counts["non_ripple_or_artifact"]
        score_rows.append(
            {
                "raw_window_score_bin": bin_name,
                "total": len(subset),
                "clear_ripple_like": counts["clear_ripple_like"],
                "ambiguous": counts["ambiguous"],
                "non_ripple_or_artifact": counts["non_ripple_or_artifact"],
                "insufficient_information": counts["insufficient_information"],
                "resolved_binary_count": resolved,
                "clear_fraction_resolved": (
                    counts["clear_ripple_like"] / resolved if resolved else math.nan
                ),
            }
        )

    confidence_rows = []
    for group, rows in groups.items():
        for morphology in sorted(MORPHOLOGY):
            counts = Counter(
                row["confidence"] for row in rows if row["morphology_label"] == morphology
            )
            confidence_rows.append(
                {"group": group, "morphology_label": morphology,
                 "high": counts["high"], "medium": counts["medium"], "low": counts["low"]}
            )

    write_csv(output / "decoded_reviewer_A_labels_PRIVATE.csv", joined)
    write_csv(output / "category_summary.csv", summaries)
    write_csv(output / "season_summary.csv", seasonal)
    write_csv(output / "model_only_score_summary.csv", score_rows)
    write_csv(output / "confidence_summary.csv", confidence_rows)

    manual_summary = summaries[0]
    model_summary = summaries[1]
    difference = (
        model_summary["clear_fraction_resolved"]
        - manual_summary["clear_fraction_resolved"]
    )
    difference_low, difference_high, difference_repetitions = (
        cluster_bootstrap_group_difference(
            joined, seed=args.seed + 100, repetitions=args.bootstrap_repetitions
        )
    )
    comparison = [{
        "contrast": "model_only_minus_manual_missed_resolved_clear_fraction",
        "difference": difference,
        "night_cluster_bootstrap95_low": difference_low,
        "night_cluster_bootstrap95_high": difference_high,
        "valid_bootstrap_repetitions": difference_repetitions,
        "interpretation_warning": (
            "descriptive only: groups use different center-selection rules and are selected disagreements"
        ),
    }]
    write_csv(output / "group_comparison.csv", comparison)
    report = f"""# Single-reviewer blinded patch audit

## Validation

- Completed form: `{labels}`
- Completed rows: {validation['completed_rows']}; all expected blind IDs were present exactly once.
- Required primary and secondary fields passed validation.
- All {preset_matches} rows exactly match the GUI's automatic secondary-field presets. Therefore
  confidence, band, coherence, and artifact-subtype fields are not analyzed as independent judgments;
  the independently informative reviewer decision is the primary morphology label.
- Label-file SHA-256: `{sha256(labels)}`
- This is a **single-reviewer** audit. It does not provide inter-reviewer agreement or consensus labels.

## Manual-ripple / model-missed patches

Reviewer A classified {manual_summary['clear_ripple_like']} of {manual_summary['total']} as clear ripple-like
({pct(manual_summary['clear_fraction_all'])}), {manual_summary['ambiguous']} as ambiguous
({pct(manual_summary['ambiguous_fraction_all'])}), {manual_summary['non_ripple_or_artifact']} as non-ripple/artifact
({pct(manual_summary['artifact_fraction_all'])}), and {manual_summary['insufficient_information']} as insufficient information.

After excluding ambiguous and insufficient cases, the clear-ripple fraction was
{manual_summary['clear_ripple_like']}/{manual_summary['resolved_binary_count']} =
{pct(manual_summary['clear_fraction_resolved'])}. The night-cluster bootstrap 95% interval was
{pct(manual_summary['clear_fraction_resolved_night_cluster_bootstrap95_low'])}–
{pct(manual_summary['clear_fraction_resolved_night_cluster_bootstrap95_high'])}.
If ambiguous cases are treated first as non-ripple and then as ripple, the evaluable-case bounds are
{pct(manual_summary['ambiguous_lower_clear_fraction_evaluable'])}–
{pct(manual_summary['ambiguous_upper_clear_fraction_evaluable'])}.

Interpretation: the clear cases are reviewer-verified difficult-positive morphology, but this folder is
defined by zero overlap with the **final retained component**, not by a negative score on the exact
41 x 41 crop. Therefore this result audits label/morphology correctness and localization disagreement;
it does not by itself measure patch-classifier false-negative rate.

The fact that {manual_summary['non_ripple_or_artifact']} manual-catalog patches were judged
non-ripple/artifact should not be interpreted immediately as {manual_summary['non_ripple_or_artifact']}
incorrect catalog entries. It may reflect label noise, coordinate/crop mismatch, weak morphology that
requires wider context, or limitations of a single-reviewer 41 x 41 assessment.

## Model-only / manual-unmarked patches

Reviewer A classified {model_summary['clear_ripple_like']} of {model_summary['total']} as clear ripple-like
({pct(model_summary['clear_fraction_all'])}), {model_summary['ambiguous']} as ambiguous
({pct(model_summary['ambiguous_fraction_all'])}), {model_summary['non_ripple_or_artifact']} as non-ripple/artifact
({pct(model_summary['artifact_fraction_all'])}), and {model_summary['insufficient_information']} as insufficient information.

After excluding ambiguous and insufficient cases, the conditional clear-ripple yield was
{model_summary['clear_ripple_like']}/{model_summary['resolved_binary_count']} =
{pct(model_summary['clear_fraction_resolved'])}. The night-cluster bootstrap 95% interval was
{pct(model_summary['clear_fraction_resolved_night_cluster_bootstrap95_low'])}–
{pct(model_summary['clear_fraction_resolved_night_cluster_bootstrap95_high'])}.
Ambiguous-case bounds among evaluable cases were
{pct(model_summary['ambiguous_lower_clear_fraction_evaluable'])}–
{pct(model_summary['ambiguous_upper_clear_fraction_evaluable'])}.

Interpretation: this is conditional yield among >0.99 model candidates from manually positive frames,
not archive-wide precision. Reviewer-labeled non-ripple/artifact cases are candidate difficult negatives,
but should not be called independently confirmed negatives until a second review and adjudication are complete.

The resolved clear-ripple fraction was descriptively {pct(difference)} higher in the model-only group
than in the manual-missed group (night-cluster bootstrap interval for the difference:
{pct(difference_low)}–{pct(difference_high)}). This is not a controlled model comparison because the
two groups have different center-selection rules and were selected for opposite disagreement outcomes.

## Reporting limitations

1. The audit used one reviewer, so Cohen's kappa and consensus correctness are unavailable.
2. Cases were deliberately selected disagreements and are not a prevalence-representative test sample.
3. All model-only cases came from the manually positive validation-frame cohort; quiet-frame false-alarm rate is not identifiable.
4. The images are 41 x 41 crops. Ambiguous or insufficient cases may require a separately blinded wider-context review.
5. Patch-level morphology results must remain separate from frame-, object-, and event-level performance.
"""
    (output / "evaluation_report.md").write_text(report)
    response_draft = f"""# Preliminary reviewer-response text: patch disagreement audit

We performed a blinded morphology audit of all 720 strict patch-level disagreements at the
radius-125, smoothed-score >0.99 operating point. The reviewer was shown randomized, unmarked
41 x 41 MAD-normalized time-difference crops without manual/model status, scores, dates,
coordinates, or seasons. This first-stage result is based on one reviewer; a second independent
review and adjudication are still required for consensus labels. The GUI automatically populated
confidence, band, coherence, and artifact-subtype fields, and all {preset_matches} rows retained
those defaults. We therefore analyze only the primary morphology label as an independently
entered judgment.

Among 543 model-only/manual-unmarked candidates, {model_summary['clear_ripple_like']} ({pct(model_summary['clear_fraction_all'])})
were judged clear ripple-like, {model_summary['ambiguous']} ({pct(model_summary['ambiguous_fraction_all'])}) ambiguous, and
{model_summary['non_ripple_or_artifact']} ({pct(model_summary['artifact_fraction_all'])}) non-ripple/artifact. Excluding the six
ambiguous cases, the conditional clear-ripple yield was {model_summary['clear_ripple_like']}/{model_summary['resolved_binary_count']}
= {pct(model_summary['clear_fraction_resolved'])}, with a 95% observing-night-cluster bootstrap interval of
{pct(model_summary['clear_fraction_resolved_night_cluster_bootstrap95_low'])}–
{pct(model_summary['clear_fraction_resolved_night_cluster_bootstrap95_high'])}. The yield increased descriptively with the
raw model score: {score_rows[0]['clear_ripple_like']}/{score_rows[0]['resolved_binary_count']}
({pct(score_rows[0]['clear_fraction_resolved'])}) at 0.990–<0.995,
{score_rows[1]['clear_ripple_like']}/{score_rows[1]['resolved_binary_count']}
({pct(score_rows[1]['clear_fraction_resolved'])}) at 0.995–<0.999, and
{score_rows[2]['clear_ripple_like']}/{score_rows[2]['resolved_binary_count']}
({pct(score_rows[2]['clear_fraction_resolved'])}) at >=0.999.

The model-only cases were concentrated in autumn (320) and winter (188), with resolved
clear-ripple yields of {pct(seasonal[6]['clear_fraction_resolved'])} and
{pct(seasonal[7]['clear_fraction_resolved'])}, respectively. Thus, this patch audit does not
show an autumn-specific loss of visual correctness. An autumn-only difference in event totals
would additionally depend on seasonal exposure, repeated detections, and temporal event linking.

Among 177 manual-ripple/model-missed crops, {manual_summary['clear_ripple_like']} ({pct(manual_summary['clear_fraction_all'])})
were judged clear ripple-like and {manual_summary['non_ripple_or_artifact']} ({pct(manual_summary['artifact_fraction_all'])})
non-ripple/artifact in the isolated crop. This result shows that many manual-missed cases require
label or context verification; it does not establish that the original manual catalog is wrong.
Moreover, zero overlap with a final retained component can arise from stride placement,
interpolation, smoothing, morphology filtering, or ROI handling, so these 177 cases are not all
patch-classifier false negatives.

These results support the statement that many additional model candidates have ripple-like
morphology, but they do not justify calling all additional candidates true ripples or the
{model_summary['non_ripple_or_artifact']} artifact-like cases confirmed difficult negatives yet. The cohort was drawn only
from manually positive validation frames and therefore cannot estimate archive-wide precision,
quiet-frame false-alarm rate, or robustness after hard-negative retraining. The artifact-like pool
should undergo a second blinded review and adjudication before being divided by observing night
into training-only hard negatives and a locked challenge set.
"""
    (output / "preliminary_reviewer_response.md").write_text(response_draft)
    payload = {
        "status": "COMPLETE_SINGLE_REVIEWER_AUDIT",
        "validation": validation,
        "inputs": {
            "labels": str(labels), "labels_sha256": sha256(labels),
            "private_key": str(key_path), "private_key_sha256": sha256(key_path),
        },
        "bootstrap": {
            "cluster": "observing_night", "seed": args.seed,
            "requested_repetitions": args.bootstrap_repetitions,
        },
        "category_summaries": summaries,
        "descriptive_group_comparison": comparison[0],
        "limitations": [
            "single reviewer; no inter-reviewer agreement or consensus",
            "selected disagreement cohort; not prevalence representative",
            "model-only candidates originate from manually positive frames",
            "41x41 patch-only morphology review",
        ],
    }
    (output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
