#!/usr/bin/env python3
"""Build a non-destructive matched-only HTML/CSV view of validation overlays."""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame-outcomes", type=Path, required=True)
    parser.add_argument("--overlay-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--radius", type=int, required=True)
    args = parser.parse_args()

    outcomes = read_csv(args.frame_outcomes)
    overlays = {row["frame_id"]: row for row in read_csv(args.overlay_manifest)}
    selected = []
    for outcome in outcomes:
        if outcome["frame_spatial_outcome"] != "true_positive":
            continue
        row = {**overlays[outcome["frame_id"]], **outcome}
        selected.append(row)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "matched_frames.csv"
    fields = list(selected[0]) if selected else []
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in selected:
        grouped[row["observing_night"]].append(row)
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Matched-only ripple frames</title>",
        "<style>body{font-family:sans-serif;margin:2rem}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:1rem}img{max-width:100%;border:1px solid #aaa}code{font-size:.85em}</style></head><body>",
        f"<h1>Matched-only frames: threshold {args.threshold:g}, radius {args.radius}</h1>",
        f"<p>{len(selected)} frames are shown. Each contains at least one one-to-one spatial match between an eligible manual 41x41 support and an eligible model component. False-negative and unavailable frames are omitted from this review view but remain in the validation accounting.</p>",
    ]
    for night, rows in sorted(grouped.items()):
        parts.append(f"<h2>{html.escape(night)}</h2><div class='grid'>")
        for row in sorted(rows, key=lambda item: item["timestamp"]):
            relative = os.path.relpath(row["overlay_path"], output)
            caption = (
                f"{row['one_to_one_true_positive_pairs']} TP pair(s); "
                f"{row['false_negative_manual_objects']} unmatched manual; "
                f"{row['unmatched_model_fp_candidates']} unmatched model candidate(s)"
            )
            parts.append(
                f"<figure><a href='{html.escape(relative)}'><img loading='lazy' src='{html.escape(relative)}'></a>"
                f"<figcaption><code>{html.escape(row['frame_id'])}</code>: {html.escape(caption)}</figcaption></figure>"
            )
        parts.append("</div>")
    parts.append("</body></html>")
    (output / "index.html").write_text("\n".join(parts) + "\n")
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "matched-only review view; not a replacement validation cohort",
        "score_threshold": args.threshold,
        "radius_pixels": args.radius,
        "selection_rule": "frame_spatial_outcome == true_positive",
        "selected_frames": len(selected),
        "excluded_frames": len(outcomes) - len(selected),
        "source_frame_outcomes": str(args.frame_outcomes.resolve()),
        "source_overlay_manifest": str(args.overlay_manifest.resolve()),
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "README.md").write_text(
        f"# Matched-only review set\n\n"
        f"This view contains {len(selected)} radius-{args.radius} frames with at least one spatial "
        f"true-positive match at threshold {args.threshold:g}. It omits unmatched and unavailable "
        "frames only for visual review; they remain in the sensitivity calculation.\n"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
