#!/usr/bin/env python3
"""Prepare blinded CSV review forms for patch-level disagreement images.

The public package contains only randomized blind identifiers, image paths, and
blank morphology fields.  Selection class, source identifiers, timestamps,
coordinates, scores, and observing nights remain in a separate private key.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


FORM_FIELDS = [
    "blind_id",
    "reviewer_id",
    "image_path",
    "morphology_label",
    "confidence",
    "at_least_two_parallel_bands",
    "spatially_coherent_structure",
    "artifact_subtype",
    "insufficient_information_reason",
    "comments",
]

ALLOWED_MORPHOLOGY = [
    "clear_ripple_like",
    "ambiguous",
    "non_ripple_or_artifact",
    "insufficient_information",
]
ALLOWED_CONFIDENCE = ["high", "medium", "low"]
ALLOWED_TERNARY = ["yes", "no", "uncertain"]
ALLOWED_ARTIFACTS = [
    "not_applicable",
    "star_or_subtraction_residual",
    "cloud_or_large_scale_front",
    "field_of_view_or_edge",
    "instrumental",
    "unstructured_noise",
    "other",
    "uncertain",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(
    path: Path, rows: Iterable[dict[str, Any]], fields: list[str] | None = None
) -> None:
    values = list(rows)
    columns = fields or (list(values[0]) if values else [])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(values)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def blind_id(seed: int, patch_id: str) -> str:
    token = hashlib.sha256(f"patch-review|{seed}|{patch_id}".encode()).hexdigest()
    return "BR" + token[:12].upper()


def form_rows(key: list[dict[str, str]], reviewer: str, seed: int) -> list[dict[str, str]]:
    rows = [
        {
            "blind_id": row["blind_id"],
            "reviewer_id": reviewer,
            "image_path": f"images/{row['blind_id']}.png",
            "morphology_label": "",
            "confidence": "",
            "at_least_two_parallel_bands": "",
            "spatially_coherent_structure": "",
            "artifact_subtype": "",
            "insufficient_information_reason": "",
            "comments": "",
        }
        for row in key
    ]
    random.Random(seed).shuffle(rows)
    return rows


def write_html_index(path: Path, reviewer: str, rows: list[dict[str, str]]) -> None:
    cards = []
    for position, row in enumerate(rows, 1):
        identifier = html.escape(row["blind_id"])
        image_path = html.escape(row["image_path"])
        cards.append(
            f'<section class="card"><h2>{position}. {identifier}</h2>'
            f'<a href="{image_path}"><img src="{image_path}" alt="{identifier}"></a>'
            "</section>"
        )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Reviewer {html.escape(reviewer)} blinded patch index</title>
<style>
body {{ font-family: sans-serif; margin: 1rem; background: #f4f4f4; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 1rem; }}
.card {{ background: white; padding: .75rem; border: 1px solid #bbb; border-radius: 5px; }}
h1 {{ font-size: 1.4rem; }} h2 {{ font-size: .95rem; font-weight: normal; }}
img {{ width: 205px; height: 205px; image-rendering: pixelated; background: #888; }}
</style></head><body>
<h1>Reviewer {html.escape(reviewer)} blinded 41 x 41 patch index</h1>
<p>Record decisions in <code>reviewer_{html.escape(reviewer)}_patch_labels.csv</code>.
Click an image to inspect its native 41 x 41 pixels.</p>
<main class="grid">{''.join(cards)}</main></body></html>
"""
    path.write_text(document)


def validate_package(
    source_rows: list[dict[str, str]],
    key: list[dict[str, str]],
    forms: dict[str, list[dict[str, str]]],
    public: Path,
) -> dict[str, Any]:
    expected = {row["blind_id"] for row in key}
    source_ids = [row["patch_id"] for row in source_rows]
    blind_ids = [row["blind_id"] for row in key]
    checks: dict[str, bool] = {
        "source_patch_ids_unique": len(source_ids) == len(set(source_ids)),
        "blind_ids_unique": len(blind_ids) == len(set(blind_ids)),
        "key_covers_all_source_rows": len(key) == len(source_rows),
        "all_blind_images_exist": all(
            (public / "images" / f"{identifier}.png").is_file()
            for identifier in expected
        ),
        "all_blind_image_hashes_match_sources": all(
            row["source_patch_sha256"] == row["blind_image_sha256"] for row in key
        ),
    }
    forbidden = {
        "folder", "comparison_class", "label_status", "patch_id", "frame_id",
        "timestamp", "observing_night", "source_file", "center_x", "center_y",
        "raw_window_ripple_score", "operational_component_max_score",
    }
    for reviewer, rows in forms.items():
        ids = [row["blind_id"] for row in rows]
        checks[f"reviewer_{reviewer}_covers_all_cases_once"] = (
            len(ids) == len(expected) and len(ids) == len(set(ids)) and set(ids) == expected
        )
        checks[f"reviewer_{reviewer}_contains_no_private_fields"] = not (
            set(rows[0]) & forbidden
        )
    checks["reviewer_orders_differ"] = [
        row["blind_id"] for row in forms["A"]
    ] != [row["blind_id"] for row in forms["B"]]
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "source_rows": len(source_rows),
        "blind_images": len(list((public / "images").glob("*.png"))),
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=Path("reviewer1_response/manifest.csv"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("reviewer1_response/patch_blind_review"),
    )
    parser.add_argument("--seed", type=int, default=20260809)
    args = parser.parse_args()

    repo = args.repo.resolve()
    manifest = args.manifest if args.manifest.is_absolute() else repo / args.manifest
    output = args.output if args.output.is_absolute() else repo / args.output
    manifest = manifest.resolve()
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output exists and is non-empty: {output}")

    public = output / "public_review"
    private = output / "private_key_DO_NOT_SHARE"
    images = public / "images"
    images.mkdir(parents=True)
    private.mkdir(parents=True)

    source_rows = read_csv(manifest)
    if not source_rows:
        raise ValueError(f"empty manifest: {manifest}")
    required = {
        "patch_id", "folder", "comparison_class", "label_status", "frame_id",
        "timestamp", "observing_night", "patch_path", "patch_sha256",
    }
    missing = required - set(source_rows[0])
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")

    key: list[dict[str, str]] = []
    for row in source_rows:
        identifier = blind_id(args.seed, row["patch_id"])
        source_path = (manifest.parent / row["patch_path"]).resolve()
        target_path = images / f"{identifier}.png"
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        source_hash = sha256(source_path)
        if source_hash != row["patch_sha256"]:
            raise ValueError(f"source hash mismatch: {source_path}")
        shutil.copy2(source_path, target_path)
        key.append(
            {
                "blind_id": identifier,
                **row,
                "source_patch_absolute_path": str(source_path),
                "source_patch_sha256": source_hash,
                "blind_image_relative_path": str(target_path.relative_to(output)),
                "blind_image_sha256": sha256(target_path),
            }
        )
    key.sort(key=lambda row: row["blind_id"])
    write_csv(private / "blind_decoding_key.csv", key)

    forms = {
        "A": form_rows(key, "A", args.seed + 101),
        "B": form_rows(key, "B", args.seed + 202),
    }
    for reviewer, rows in forms.items():
        write_csv(
            public / f"reviewer_{reviewer}_patch_labels.csv", rows, FORM_FIELDS
        )
        write_html_index(
            public / f"reviewer_{reviewer}_patch_index.html", reviewer, rows
        )

    counts = Counter(row["folder"] for row in source_rows)
    summary = {
        "status": "COMPLETE_BLIND_REVIEW_PACKAGE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "source_manifest": str(manifest),
        "source_manifest_sha256": sha256(manifest),
        "case_count": len(source_rows),
        "private_source_class_counts": dict(sorted(counts.items())),
        "reviewers": ["A", "B"],
        "image_size_pixels": [41, 41],
        "blinding": {
            "public_forms_hide_source_class": True,
            "public_forms_hide_manual_and_model_status": True,
            "public_forms_hide_scores_and_metadata": True,
            "reviewer_orders_independently_randomized": True,
            "private_key_must_remain_hidden_until_both_forms_are_locked": True,
        },
        "allowed_values": {
            "morphology_label": ALLOWED_MORPHOLOGY,
            "confidence": ALLOWED_CONFIDENCE,
            "ternary_fields": ALLOWED_TERNARY,
            "artifact_subtype": ALLOWED_ARTIFACTS,
        },
    }
    (output / "package_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")

    instructions = f"""# Blinded patch review instructions

Review all {len(source_rows)} images independently. Do not discuss individual
cases with the other reviewer until both completed CSV files have been saved
and locked. Do not open or share `../private_key_DO_NOT_SHARE/` during review.

Each image is a grayscale 41 x 41 patch. The selection category, source frame,
manual/model status, score, date, season, and coordinate are intentionally
hidden. After running `scripts/add_patch_review_gui.py`, the quickest workflow
is the reviewer-specific `reviewer_A_clickable_review.html` or
`reviewer_B_clickable_review.html` file. It provides one-click labels, keyboard
shortcuts, automatic local saving, and CSV export. The static HTML index and
blank CSV remain available as a fallback.

The clickable tool fills editable secondary-field defaults after a quick
label. Adjust those defaults whenever they do not describe the image. Export a
CSV regularly because browser-local saving is specific to that browser and
computer.

## Required fields

Fill every row in these columns:

- `morphology_label`: `clear_ripple_like`, `ambiguous`,
  `non_ripple_or_artifact`, or `insufficient_information`.
- `confidence`: `high`, `medium`, or `low`.
- `at_least_two_parallel_bands`: `yes`, `no`, or `uncertain`.
- `spatially_coherent_structure`: `yes`, `no`, or `uncertain`.
- `artifact_subtype`: `{', '.join(ALLOWED_ARTIFACTS)}`.

Use `not_applicable` for `artifact_subtype` when the case is judged
`clear_ripple_like`. Use `insufficient_information_reason` only when useful,
and use `comments` for brief observations rather than discussing cases during
independent review.

## Decision rule

Judge only the morphology visible in the supplied patch. Do not assume that a
case is positive or negative because it was included. Use `ambiguous` when the
image is usable but ripple morphology is uncertain. Use
`insufficient_information` when the patch itself cannot support a judgment.

The 41 x 41 review answers a patch-appearance question. Cases requiring wider
spatial or temporal context should be marked `insufficient_information` or
`ambiguous` and can undergo a separately blinded context review afterward.
"""
    (public / "REVIEWER_INSTRUCTIONS.md").write_text(instructions)
    (private / "PRIVATE_README.md").write_text(
        "# Private decoding key\n\nDo not share or open this directory until "
        "both reviewers have returned locked forms. The CSV reveals selection "
        "class, source frames, observing nights, coordinates, and model scores.\n"
    )

    validation = validate_package(source_rows, key, forms, public)
    (output / "validation_checks.json").write_text(
        json.dumps(validation, indent=2) + "\n"
    )
    if validation["status"] != "PASS":
        raise RuntimeError("blind review package validation failed")
    print(json.dumps({**summary, "validation": validation}, indent=2))


if __name__ == "__main__":
    main()
