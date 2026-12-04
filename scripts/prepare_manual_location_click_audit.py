#!/usr/bin/env python3
"""Prepare randomized manifests for the two-stage manual-location click audit."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import stat
from typing import Any


STAMP = re.compile(r"(?P<stamp>\d{12})oh_imagedata0\.nc$")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def blind_id(prefix: str, seed: int, value: str) -> str:
    digest = hashlib.sha256(f"{prefix}|{seed}|{value}".encode()).hexdigest()
    return prefix + digest[:10].upper()


def temporal_neighbors(source: Path) -> tuple[str, str]:
    """Find the immediate archive neighbors in the same observing-night folder."""
    paths = []
    for candidate in source.parent.glob("*oh_imagedata0.nc"):
        match = STAMP.search(candidate.name)
        if match:
            paths.append((match.group("stamp"), candidate.resolve()))
    paths.sort()
    resolved = source.resolve()
    index = next(
        (number for number, (_, path) in enumerate(paths) if path == resolved),
        None,
    )
    if index is None:
        raise ValueError(f"source frame was not found in its archive folder: {source}")
    previous = str(paths[index - 1][1]) if index > 0 else ""
    following = str(paths[index + 1][1]) if index + 1 < len(paths) else ""
    return previous, following


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-overlay-manifest", type=Path, required=True)
    parser.add_argument("--manual-object-outcomes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260724)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overlays = read_csv(args.manual_overlay_manifest)
    outcomes = read_csv(args.manual_object_outcomes)
    evaluable_count = sum(
        row["inference_available"].strip().lower() == "true" for row in outcomes
    )
    unavailable_count = len(outcomes) - evaluable_count
    overlay_by_id = {row["manual_annotation_id"]: row for row in overlays}
    eligible_ids = {row["manual_annotation_id"] for row in outcomes}
    if len(eligible_ids) != len(outcomes):
        raise ValueError("manual-object outcome IDs are not unique")
    missing = eligible_ids - set(overlay_by_id)
    if missing:
        raise ValueError(f"{len(missing)} eligible manual IDs lack overlay metadata")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for annotation_id in eligible_ids:
        row = overlay_by_id[annotation_id]
        grouped[row["frame_id"]].append(row)

    frame_rows: dict[str, dict[str, Any]] = {}
    annotation_key = []
    for frame_id, annotations in grouped.items():
        annotations.sort(key=lambda row: row["manual_annotation_id"])
        first = annotations[0]
        source = Path(first["source_filename"]).resolve()
        previous, following = temporal_neighbors(source)
        frame_blind_id = blind_id("BMF", args.seed, frame_id)
        frame_rows[frame_id] = {
            "blind_frame_id": frame_blind_id,
            "source_filename": str(source),
            "previous_source_filename": previous,
            "following_source_filename": following,
        }
        for row in annotations:
            annotation_key.append(
                {
                    "blind_frame_id": frame_blind_id,
                    "frame_id": frame_id,
                    "timestamp": row["timestamp"],
                    "season": row["season"],
                    "manual_annotation_id": row["manual_annotation_id"],
                    "blind_manual_id": blind_id(
                        "BM", args.seed, row["manual_annotation_id"]
                    ),
                    "centroid_x": row["centroid_x"],
                    "centroid_y": row["centroid_y"],
                    "source_filename": str(source),
                }
            )

    output = args.output.resolve()
    private = output / "private_keys_DO_NOT_SHARE_WITH_REVIEWERS"
    public = output / "reviewer_manifests"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(private / "manual_location_randomization_key.csv", annotation_key)

    for reviewer, offset in (("A", 1), ("B", 2)):
        frame_ids = sorted(grouped)
        random.Random(args.seed + offset).shuffle(frame_ids)
        review_order = {
            frame_id: number for number, frame_id in enumerate(frame_ids, 1)
        }
        reviewer_rows = []
        for key in annotation_key:
            frame = frame_rows[key["frame_id"]]
            reviewer_rows.append(
                {
                    "blind_frame_id": key["blind_frame_id"],
                    "blind_manual_id": key["blind_manual_id"],
                    # The GUI treats this opaque ID as the join key.
                    "manual_annotation_id": key["blind_manual_id"],
                    "centroid_x": key["centroid_x"],
                    "centroid_y": key["centroid_y"],
                    "source_filename": frame["source_filename"],
                    "previous_source_filename": frame[
                        "previous_source_filename"
                    ],
                    "following_source_filename": frame[
                        "following_source_filename"
                    ],
                    "review_order": review_order[key["frame_id"]],
                }
            )
        reviewer_rows.sort(
            key=lambda row: (int(row["review_order"]), row["blind_manual_id"])
        )
        write_csv(public / f"reviewer_{reviewer}_audit_manifest.csv", reviewer_rows)

    readme = f"""# Manual-location click audit (radius 150)

This package contains {len(grouped)} frames and {len(annotation_key)} radius-150
manual locations. Of those locations, {evaluable_count} have model inference and
{unavailable_count} are inference-unavailable. All are included because checking
the manual catalog itself does not depend on model availability.

The GUI enforces two stages on every frame:

1. **Blind discovery:** existing manual locations are hidden. Click every visible
   ripple center, then assign `p`, `n`, `a`, or `u` and press Enter.
2. **Manual-location audit:** the 41x41 supports and manual centers appear on top.
   Verify each location and add any ripple that is still missing.

Run from the RRP project directory:

```bash
{output / 'run_reviewer_A.sh'}
```

Equivalent direct command:

```bash
/glade/work/jiahuih/conda-envs/RRP_env/bin/python \\
  interactive_ripple_selector.py audit \\
  --manifest {public / 'reviewer_A_audit_manifest.csv'} \\
  --reviewer A \\
  --output {output / 'completed_reviews'}
```

Controls:

- Blind stage: left click adds a ripple; right click removes the nearest click;
  choose a frame label with the visible buttons, then click **Reveal marks**.
  The keyboard shortcuts `p`=ripple present, `n`=no ripple, `a`=ambiguous,
  `u`=unusable, and Enter continue to work.
- Revealed stage: choose Correct, Incorrect, or Uncertain, then left click each
  manual center. Right click still means incorrect and middle click means
  uncertain. The **Next frame** button becomes available after every mark has
  been reviewed. Press `m` to toggle add-missed mode, then left click missing
  ripple centers; `z` removes the last post-reveal click.
- The visible Previous and Save & quit buttons replace the need to remember
  shortcuts. Enter/right arrow still advances, `b` goes back, and `q` saves and
  quits. Results autosave after every action.

The session autosaves after every action. Do not give reviewers the directory
`private_keys_DO_NOT_SHARE_WITH_REVIEWERS`; it maps opaque IDs to catalog IDs,
timestamps, and seasons for analysis after review.
    """
    (output / "README.md").write_text(readme.strip() + "\n")
    for reviewer in ("A", "B"):
        launcher = output / f"run_reviewer_{reviewer}.sh"
        launcher.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f'project_root="{Path(__file__).resolve().parents[1]}"\n'
            f'package_root="{output}"\n'
            'if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then\n'
            '  echo "ERROR: no graphical display is available in this shell." >&2\n'
            '  echo "Reconnect with SSH X forwarding (ssh -Y ...) or use a '
            'graphical VNC/desktop session, then run this launcher again." >&2\n'
            "  exit 2\n"
            "fi\n"
            'mkdir -p "${package_root}/completed_reviews" '
            '"${package_root}/matplotlib_cache"\n'
            'export MPLCONFIGDIR="${package_root}/matplotlib_cache"\n'
            'cd "${project_root}"\n'
            'echo "Loading the audit interface; scientific-library startup '
            'usually takes 10-20 seconds on Derecho..."\n'
            'exec /glade/work/jiahuih/conda-envs/RRP_env/bin/python '
            "interactive_ripple_selector.py audit "
            f'--manifest "${{package_root}}/reviewer_manifests/'
            f'reviewer_{reviewer}_audit_manifest.csv" '
            f'--reviewer "{reviewer}" '
            '--output "${package_root}/completed_reviews"\n'
        )
        launcher.chmod(
            launcher.stat().st_mode
            | stat.S_IXUSR
            | stat.S_IXGRP
        )
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE_MANUAL_LOCATION_CLICK_AUDIT_PACKAGE",
        "seed": args.seed,
        "frames": len(grouped),
        "manual_locations": len(annotation_key),
        "manual_locations_with_inference": evaluable_count,
        "manual_locations_inference_unavailable": unavailable_count,
        "reviewers": ["A", "B"],
        "roi_radius_pixels": 150,
        "support_size_pixels": 41,
        "manual_locations_hidden_until_blind_decision_locked": True,
        "manual_overlay_manifest": str(args.manual_overlay_manifest.resolve()),
        "manual_object_outcomes": str(args.manual_object_outcomes.resolve()),
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
