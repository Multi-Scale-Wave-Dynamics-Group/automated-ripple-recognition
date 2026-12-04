#!/usr/bin/env python3
"""Audit whether Reviewer 1 patch-robustness experiments may be run.

This script deliberately performs no model inference or training.  It enforces
the label-provenance and leakage gates in
``configs/reviewer1_patch_robustness.yaml`` and writes a versioned failure
report when the required inputs are unavailable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


VERSION = "20260730_v1"
REQUIRED_RESULT_FILES = (
    "hard_negative_challenge_predictions.csv",
    "hard_negative_challenge_metrics.csv",
    "hard_negative_challenge_confusion_matrices.csv",
    "hard_negative_training_runs.csv",
    "hard_negative_training_effects.csv",
    "hard_negative_training_summary.csv",
    "patch_selection_robustness_runs.csv",
    "patch_selection_robustness_summary.csv",
    "patch_selection_robustness_effects.csv",
    "manuscript/section_x_patch_robustness.txt",
    "manuscript/reviewer1_robustness_response.txt",
    "manuscript/section_x_table.tex",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows: Iterable[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def completed_count(path: Path, field: str) -> int:
    return sum(bool(row.get(field, "").strip()) for row in read_rows(path))


def split_inventory(path: Path) -> tuple[list[dict[str, object]], list[str]]:
    rows = read_rows(path)
    inventory: list[dict[str, object]] = []
    errors: list[str] = []
    for repeat in sorted({int(row["repeat_number"]) for row in rows}):
        subset = [row for row in rows if int(row["repeat_number"]) == repeat]
        test = [row for row in subset if row["split"] == "test"]
        classes = Counter(row["class_label"] for row in test)
        inventory.append(
            {
                "repeat_number": repeat,
                "random_seed": test[0]["random_seed"] if test else "",
                "test_patches": len(test),
                "positive_patches": classes["ripple"],
                "negative_patches_unadjudicated": classes["none"],
                "independently_audited_negative_patches": 0,
                "status": "NOT_A_LOCKED_MODEL_TEST_SET",
            }
        )
        for field in ("observing_night_id", "event_id", "patch_hash"):
            seen: dict[str, str] = {}
            for row in subset:
                value = row.get(field, "")
                if field == "event_id" and value in {"", "NA", "None"}:
                    continue
                split = row["split"]
                if value in seen and seen[value] != split:
                    errors.append(
                        f"repeat {repeat}: {field} {value} crosses "
                        f"{seen[value]}/{split}"
                    )
                seen[value] = split
    return inventory, errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = (
        args.output.resolve()
        if args.output
        else repo / "outputs" / f"reviewer1_patch_robustness_{VERSION}"
    )
    output.mkdir(parents=True, exist_ok=True)

    sources = [
        (
            "grouped_negative_patch_review_A",
            repo / "outputs/multilevel_evaluation_20260723_v1/patches/negative_patch_review_form_A.csv",
            "morphology_label",
            "patch",
            "A",
        ),
        (
            "grouped_negative_patch_review_B",
            repo / "outputs/multilevel_evaluation_20260723_v1/patches/negative_patch_review_form_B.csv",
            "morphology_label",
            "patch",
            "B",
        ),
        (
            "unmatched_component_review_A",
            repo / "outputs/reviewer1_unmatched_component_audit_20260729_v1/review/reviewer_A_morphology.csv",
            "morphology_label",
            "component_sequence",
            "A",
        ),
        (
            "unmatched_component_review_B",
            repo / "outputs/reviewer1_unmatched_component_audit_20260729_v1/review/reviewer_B_morphology.csv",
            "morphology_label",
            "component_sequence",
            "B",
        ),
        (
            "legacy_frame_review_A",
            repo / "outputs/legacy_validation/reviewer_A_frame_candidate_form_completed.csv",
            "morphology_label",
            "frame_candidate",
            "A_only",
        ),
    ]
    input_rows: list[dict[str, object]] = []
    for name, path, field, unit, reviewers in sources:
        rows = read_rows(path)
        completed = completed_count(path, field)
        clear_negative = sum(
            row.get(field, "").strip()
            in {"non_ripple_or_artifact", "clear_non_ripple_or_artifact"}
            for row in rows
        )
        independently_audited = (
            0
            if reviewers in {"A", "B", "A_only"}
            else clear_negative
        )
        input_rows.append(
            {
                "source": name,
                "path": str(path),
                "analysis_unit": unit,
                "rows": len(rows),
                "completed_labels": completed,
                "clear_non_ripple_or_artifact_labels": clear_negative,
                "independently_audited_eligible_patches": independently_audited,
                "eligibility": (
                    "INELIGIBLE_SINGLE_REVIEWER_FRAME_LEVEL"
                    if name == "legacy_frame_review_A"
                    else "INELIGIBLE_NO_COMPLETED_CONSENSUS"
                ),
            }
        )

    split_path = (
        repo
        / "outputs/reconstructed_ablation_corrected/manifests/"
        "night_splits_9814fc39f293.csv"
    )
    inventory, split_errors = split_inventory(split_path)

    diagnostic_path = (
        repo
        / "outputs/manual_location_validation_20260722/"
        "patch_level_diagnostic_threshold095/summary.json"
    )
    diagnostic = json.loads(diagnostic_path.read_text())
    limitations = " ".join(diagnostic.get("limitations", []))
    lineage_recoverable = "training membership is not recoverable" not in limitations

    eligible_hard_negatives = sum(
        int(row["independently_audited_eligible_patches"]) for row in input_rows
    )
    checks = [
        {
            "check": "independently audited hard-negative patches available",
            "status": "PASS" if eligible_hard_negatives else "FAIL",
            "detail": f"eligible patch count={eligible_hard_negatives}",
        },
        {
            "check": "locked-checkpoint training membership recoverable",
            "status": "PASS" if lineage_recoverable else "FAIL",
            "detail": (
                "checkpoint membership is documented as unrecoverable; overlap "
                "with reconstructed patch splits cannot be excluded"
            ),
        },
        {
            "check": "reconstructed grouped split internally leakage-free",
            "status": "PASS" if not split_errors else "FAIL",
            "detail": "no night/event/hash crossing" if not split_errors else "; ".join(split_errors[:5]),
        },
        {
            "check": "hard-negative challenge does not overlap training",
            "status": "FAIL",
            "detail": "cannot test overlap because no eligible challenge patches exist",
        },
        {
            "check": "patch-level and event-level results kept separate",
            "status": "PASS",
            "detail": "legacy frame/component reviews were rejected as patch endpoints",
        },
    ]
    failed = [row for row in checks if row["status"] == "FAIL"]
    if not failed:
        raise RuntimeError(
            "Preflight unexpectedly passed; this guard script must be replaced "
            "by the registered training/evaluation pipeline before model runs."
        )

    write_rows(
        output / "input_availability_audit.csv",
        input_rows,
        [
            "source",
            "path",
            "analysis_unit",
            "rows",
            "completed_labels",
            "clear_non_ripple_or_artifact_labels",
            "independently_audited_eligible_patches",
            "eligibility",
        ],
    )
    write_rows(
        output / "standard_split_inventory.csv",
        inventory,
        [
            "repeat_number",
            "random_seed",
            "test_patches",
            "positive_patches",
            "negative_patches_unadjudicated",
            "independently_audited_negative_patches",
            "status",
        ],
    )
    write_rows(
        output / "consistency_checks.csv",
        checks,
        ["check", "status", "detail"],
    )

    generated = [
        "input_availability_audit.csv",
        "standard_split_inventory.csv",
        "consistency_checks.csv",
        "requested_output_status.csv",
        "FINAL_REPORT.md",
    ]
    output_status = [
        {
            "output_path": str(output / name),
            "status": "GENERATED_BLOCKER_AUDIT",
            "reason": "safe preflight artifact",
        }
        for name in generated
    ]
    output_status.extend(
        {
            "output_path": str(output / name),
            "status": "NOT_CREATED_SAFETY_STOP",
            "reason": (
                "Part 4 preflight failed: no consensus-audited hard-negative "
                "patches and locked-checkpoint overlap cannot be excluded"
            ),
        }
        for name in REQUIRED_RESULT_FILES
    )
    write_rows(
        output / "requested_output_status.csv",
        output_status,
        ["output_path", "status", "reason"],
    )

    checkpoint = Path(diagnostic["checkpoint"])
    standard_sizes = ", ".join(
        f"repeat {row['repeat_number']}: {row['test_patches']}"
        for row in inventory
    )
    report = f"""# Reviewer 1 patch-robustness preflight: BLOCKED

Generated: {datetime.now(timezone.utc).isoformat()}

The required experiments were not run because mandatory consistency checks
failed. No performance result has been fabricated.

## Exact inventory

- Eligible independently audited hard-negative challenge patches: **{eligible_hard_negatives}**.
- Exact hard-negative challenge-set size: **unavailable (no valid challenge set)**.
- Exact locked-model standard test-set size: **unavailable**. The only locked
  checkpoint patch evaluation is a 194-patch reconstructed validation
  diagnostic whose own provenance states that training overlap cannot be
  excluded.
- Reconstructed grouped test candidates (for newly trained models only):
  {standard_sizes}. Their negative patches are explicitly unadjudicated.
- Retraining conditions executed: **0** (the requested minimum was 3).
- Key hard-negative metric changes: **unavailable**.
- Robustness conclusion: **indeterminate**, not robust and not sensitive.

## Blocking evidence

The two 183-patch negative review forms and the two 408-component review forms
contain zero completed morphology labels. The legacy completed form contains
5 non-ripple/artifact decisions, but it is a single-reviewer, frame-level
artifact and is therefore ineligible for an independently audited patch-level
challenge set.

The locked deployment checkpoint is `{checkpoint}` (SHA-256
`{sha256(checkpoint)}`). Its saved diagnostic explicitly states that training
membership is unrecoverable and that evaluated patches may overlap training.
Consequently, no-overlap with a reconstructed standard test set cannot be
verified.

## Safety stop

The requested prediction, metric, retraining, robustness, LaTeX, and
manuscript-result files were intentionally not created. Creating them with
empty metrics or prose containing an unverified conclusion would violate the
requirements to stop on a failed consistency check, avoid placeholders, and
avoid fabricated results. See `requested_output_status.csv` for every requested
path and its status.
"""
    (output / "FINAL_REPORT.md").write_text(report)
    print(report)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
