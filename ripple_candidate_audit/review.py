from __future__ import annotations

from collections import Counter
import csv
import math
from pathlib import Path
import random
from typing import Any

from .io import read_csv, write_csv

MORPHOLOGY = {
    "clear_ripple_like", "ambiguous", "non_ripple_or_artifact", "insufficient_information",
}
CONFIDENCE = {"high", "medium", "low"}
TERNARY = {"yes", "no", "uncertain"}
BOOKKEEPING = {
    "unique_candidate", "duplicate_component", "spatial_fragment",
    "repeated_temporal_detection", "should_match_manual",
    "coordinate_or_matching_error", "uncertain_bookkeeping",
}
MORPH_FIELDS = [
    "blind_id", "reviewer_id", "morphology_label", "confidence",
    "visible_in_original", "visible_in_time_difference", "visible_after_MAD",
    "at_least_two_bands", "temporal_coherence", "artifact_subtype", "comments",
]
BOOK_FIELDS = ["candidate_id", "reviewer_id", "bookkeeping_labels", "comments"]


def make_forms(output: Path, seed: int) -> None:
    key = read_csv(output / "review/blind_key_private.csv")
    for reviewer, offset in (("A", 101), ("B", 202)):
        ids = [row["blind_id"] for row in key]
        random.Random(seed + offset).shuffle(ids)
        write_csv(output / f"review/reviewer_{reviewer}_morphology.csv",
                  [{"blind_id": value, "reviewer_id": reviewer, **{field: "" for field in MORPH_FIELDS[2:]}}
                   for value in ids], MORPH_FIELDS)
        candidates = [row["candidate_id"] for row in key]
        random.Random(seed + offset + 1).shuffle(candidates)
        write_csv(output / f"review/reviewer_{reviewer}_bookkeeping.csv",
                  [{"candidate_id": value, "reviewer_id": reviewer, "bookkeeping_labels": "", "comments": ""}
                   for value in candidates], BOOK_FIELDS)


def forms_complete(path: Path, expected: set[str], id_field: str = "blind_id") -> bool:
    if not path.is_file():
        return False
    rows = read_csv(path)
    return len(rows) == len(expected) and {row.get(id_field, "") for row in rows} == expected and all(
        row.get("morphology_label", "") in MORPHOLOGY for row in rows
    )


def validate_morphology(rows: list[dict[str, str]], expected: set[str], reviewer: str) -> None:
    ids = [row.get("blind_id", "") for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError(f"reviewer {reviewer}: duplicate, missing, or unknown blind IDs")
    for row in rows:
        if row.get("reviewer_id") != reviewer:
            raise ValueError(f"reviewer {reviewer}: wrong reviewer_id")
        if row.get("morphology_label") not in MORPHOLOGY:
            raise ValueError(f"reviewer {reviewer}: invalid or blank morphology label")
        if row.get("confidence") not in CONFIDENCE:
            raise ValueError(f"reviewer {reviewer}: invalid or blank confidence")
        for field in ("visible_in_original", "visible_in_time_difference", "visible_after_MAD",
                      "at_least_two_bands", "temporal_coherence"):
            if row.get(field) not in TERNARY:
                raise ValueError(f"reviewer {reviewer}: invalid or blank {field}")


def _kappa(a: list[str], b: list[str]) -> float:
    labels = sorted(MORPHOLOGY)
    total = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / total
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[label] / total * cb[label] / total for label in labels)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def ingest(a_path: Path, b_path: Path, output: Path) -> dict[str, Any]:
    key = read_csv(output / "review/blind_key_private.csv")
    expected = {row["blind_id"] for row in key}
    a, b = read_csv(a_path), read_csv(b_path)
    validate_morphology(a, expected, "A"); validate_morphology(b, expected, "B")
    by_a, by_b = {row["blind_id"]: row for row in a}, {row["blind_id"]: row for row in b}
    labels_a = [by_a[key]["morphology_label"] for key in sorted(expected)]
    labels_b = [by_b[key]["morphology_label"] for key in sorted(expected)]
    confusion = Counter(zip(labels_a, labels_b))
    agreements = sum(x == y for x, y in zip(labels_a, labels_b))
    disagreements = []
    for blind_id in sorted(expected):
        if by_a[blind_id]["morphology_label"] != by_b[blind_id]["morphology_label"]:
            disagreements.append({
                "blind_id": blind_id, "reviewer_A_label": by_a[blind_id]["morphology_label"],
                "reviewer_B_label": by_b[blind_id]["morphology_label"],
                "consensus_morphology_label": "", "adjudicator_or_discussion_record": "", "notes": "",
            })
    write_csv(output / "review/adjudication_required.csv", disagreements)
    write_csv(output / "results/reviewer_confusion_matrix.csv", [
        {"reviewer_A_label": left, "reviewer_B_label": right, "count": confusion[(left, right)]}
        for left in sorted(MORPHOLOGY) for right in sorted(MORPHOLOGY)
    ])
    stats = {
        "reviewed_per_reviewer": len(expected), "raw_agreement_count": agreements,
        "raw_agreement_percent": 100 * agreements / len(expected),
        "cohens_kappa": _kappa(labels_a, labels_b), "disagreement_count": len(disagreements),
    }
    write_csv(output / "results/reviewer_agreement.csv", [stats])
    return stats


def adjudicate(path: Path, output: Path) -> dict[str, Any]:
    key = read_csv(output / "review/blind_key_private.csv")
    candidate_by_blind = {row["blind_id"]: row["candidate_id"] for row in key}
    a = {row["blind_id"]: row for row in read_csv(output / "review/completed_reviewer_A_morphology.csv")}
    b = {row["blind_id"]: row for row in read_csv(output / "review/completed_reviewer_B_morphology.csv")}
    decisions = {row["blind_id"]: row for row in read_csv(path)}
    consensus = []
    for blind_id, candidate_id in candidate_by_blind.items():
        if a[blind_id]["morphology_label"] == b[blind_id]["morphology_label"]:
            label, source = a[blind_id]["morphology_label"], "reviewer_agreement"
        else:
            row = decisions.get(blind_id)
            if not row or row.get("consensus_morphology_label") not in MORPHOLOGY:
                raise ValueError(f"missing valid adjudication for {blind_id}")
            label, source = row["consensus_morphology_label"], "documented_adjudication"
        consensus.append({"blind_id": blind_id, "candidate_id": candidate_id,
                          "consensus_morphology_label": label, "consensus_source": source})
    write_csv(output / "review/consensus_morphology.csv", consensus)
    counts = Counter(row["consensus_morphology_label"] for row in consensus)
    usable = len(consensus) - counts["insufficient_information"]
    summary = {
        "N_reviewed": len(consensus), "N_insufficient": counts["insufficient_information"],
        "N_usable": usable, "N_clear": counts["clear_ripple_like"],
        "N_ambiguous": counts["ambiguous"], "N_artifact": counts["non_ripple_or_artifact"],
        "P_clear": 100 * counts["clear_ripple_like"] / usable if usable else math.nan,
        "P_ambiguous": 100 * counts["ambiguous"] / usable if usable else math.nan,
        "P_artifact": 100 * counts["non_ripple_or_artifact"] / usable if usable else math.nan,
    }
    if summary["N_clear"] + summary["N_ambiguous"] + summary["N_artifact"] != usable:
        raise AssertionError("morphology accounting identity failed")
    write_csv(output / "results/candidate_audit_overall.csv", [summary])
    return summary

