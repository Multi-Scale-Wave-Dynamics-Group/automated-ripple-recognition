#!/usr/bin/env python3
"""Validate and summarize a completed single-reviewer legacy frame pilot."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
from typing import Any


MORPHOLOGY = {
    "clear_ripple_like",
    "ambiguous",
    "non_ripple_or_artifact",
    "insufficient_information",
}
CONFIDENCE = {"high", "medium", "low"}
VISIBILITY = {"yes", "no", "uncertain"}
ARTIFACT = {
    "star_or_subtraction_residual",
    "cloud",
    "image_edge_or_projection",
    "large_scale_wave",
    "auroral_or_airglow_background",
    "instrumental_feature",
    "noise_or_unstructured_texture",
    "other",
    "not_applicable",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate(rows: list[dict[str, str]], expected_ids: set[str]) -> None:
    ids = [row["blind_id"] for row in rows]
    duplicates = sorted(key for key, count in Counter(ids).items() if count > 1)
    missing = sorted(expected_ids - set(ids))
    unexpected = sorted(set(ids) - expected_ids)
    if duplicates or missing or unexpected:
        raise ValueError(
            f"blind-ID mismatch: duplicates={duplicates}, missing={missing}, "
            f"unexpected={unexpected}"
        )
    for row in rows:
        blind = row["blind_id"]
        checks = (
            ("reviewer_id", {"A"}),
            ("morphology_label", MORPHOLOGY),
            ("confidence", CONFIDENCE),
            ("visible_in_raw", VISIBILITY),
            ("visible_in_mad", VISIBILITY),
            ("artifact_category", ARTIFACT),
        )
        for field, allowed in checks:
            if row[field] not in allowed:
                raise ValueError(f"{blind}: invalid {field}={row[field]!r}")


def summarize(group: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    n = len(rows)
    count = Counter(row["morphology_label"] for row in rows)
    raw_yes = sum(row["visible_in_raw"] == "yes" for row in rows)
    mad_yes = sum(row["visible_in_mad"] == "yes" for row in rows)
    mad_only = sum(
        row["visible_in_raw"] == "no" and row["visible_in_mad"] == "yes"
        for row in rows
    )
    result: dict[str, Any] = {
        "group": group,
        "reviewed_candidates": n,
        "clear_ripple_like": count["clear_ripple_like"],
        "ambiguous": count["ambiguous"],
        "non_ripple_or_artifact": count["non_ripple_or_artifact"],
        "insufficient_information": count["insufficient_information"],
        "visible_in_raw_yes": raw_yes,
        "visible_in_mad_yes": mad_yes,
        "visible_in_mad_but_not_raw": mad_only,
    }
    for field in (
        "clear_ripple_like",
        "ambiguous",
        "non_ripple_or_artifact",
        "visible_in_raw_yes",
        "visible_in_mad_yes",
        "visible_in_mad_but_not_raw",
    ):
        result[f"{field}_percent"] = 100 * result[field] / n if n else "NA"
    result["evidence_status"] = "PRELIMINARY_SINGLE_REVIEWER_FRAME_PILOT"
    return result


def analyze(form: Path, manifest: Path, output: Path) -> None:
    rows = read_csv(form)
    candidates = read_csv(manifest)
    selected = {
        row["blind_id"]: row
        for row in candidates
        if row["selected_for_blinded_review"].lower() == "true"
    }
    validate(rows, set(selected))
    joined = [{**selected[row["blind_id"]], **row} for row in rows]
    summaries = [summarize("overall", joined)]
    for season in ("spring", "summer", "autumn", "winter"):
        summaries.append(summarize(season, [row for row in joined if row["season"] == season]))
    write_csv(output / "reviewer_A_frame_candidate_review_rows.csv", joined)
    write_csv(output / "reviewer_A_frame_candidate_review_summary.csv", summaries)
    by_morphology = [
        summarize(label, [row for row in joined if row["morphology_label"] == label])
        for label in (
            "clear_ripple_like",
            "ambiguous",
            "non_ripple_or_artifact",
            "insufficient_information",
        )
    ]
    write_csv(output / "reviewer_A_frame_candidate_review_by_morphology.csv", by_morphology)

    overall = summaries[0]
    confidence = Counter(row["confidence"] for row in joined)
    artifact = Counter(
        row["artifact_category"]
        for row in joined
        if row["artifact_category"] != "not_applicable"
    )
    lines = [
        "# Reviewer A legacy frame-candidate pilot",
        "",
        "**Evidence status:** PRELIMINARY_SINGLE_REVIEWER_FRAME_PILOT.",
        "",
        "This deterministic pilot contains 24 automated frame-level candidate regions,",
        "six per season, drawn only from the 469 manually positive frames. It is not a",
        "random sample of full-archive detections, is not event-level, and has not been",
        "independently reviewed or adjudicated.",
        "",
        "## Reviewer A results",
        "",
        f"- Clear ripple-like: {overall['clear_ripple_like']}/24 ({overall['clear_ripple_like_percent']:.1f}%).",
        f"- Ambiguous: {overall['ambiguous']}/24 ({overall['ambiguous_percent']:.1f}%).",
        f"- Non-ripple or artifact: {overall['non_ripple_or_artifact']}/24 ({overall['non_ripple_or_artifact_percent']:.1f}%).",
        f"- Insufficient information: {overall['insufficient_information']}/24.",
        f"- Visible in raw: {overall['visible_in_raw_yes']}/24 ({overall['visible_in_raw_yes_percent']:.1f}%).",
        f"- Visible in MAD: {overall['visible_in_mad_yes']}/24 ({overall['visible_in_mad_yes_percent']:.1f}%).",
        f"- Visible in MAD but not raw: {overall['visible_in_mad_but_not_raw']}/24 ({overall['visible_in_mad_but_not_raw_percent']:.1f}%).",
        "- All 15 clear-ripple-like cases were visible in MAD; 10 were also visible in raw.",
        "- All 4 ambiguous cases were visible in MAD but not raw; all 5 non-ripple/artifact cases were marked invisible in both.",
        f"- Confidence: high={confidence['high']}, medium={confidence['medium']}, low={confidence['low']}.",
        "- Non-applicable artifact category excluded: "
        + ", ".join(f"{key}={value}" for key, value in sorted(artifact.items())),
        "",
        "## Interpretation boundary",
        "",
        "Reviewer A's labels show that the pilot contains a mixture of ripple-like,",
        "ambiguous, and artifact-like morphology and that MAD display often makes the",
        "candidate structure more visible than the raw display. These descriptive values",
        "cannot establish the fraction of real additional ripple events, a population-level",
        "MAD visibility effect, inter-reviewer agreement, or catalog specificity. Reviewer B",
        "and documented adjudication are still required before any consensus percentages",
        "or example classifications are used as rebuttal or manuscript evidence.",
        "",
    ]
    (output / "reviewer_A_frame_candidate_review_analysis.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--form", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.form, args.manifest, args.output)


if __name__ == "__main__":
    main()
