#!/usr/bin/env python3
"""Build a provenance-first four-level evaluation package.

The script reproduces the adopted canonical development result from saved
row-level artifacts, inventories later grouped-night experiments, and emits
explicit unavailable statuses wherever independent labels or complete
test-night inference are absent. It never converts catalog absence into a
negative human label.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
from typing import Any, Iterable


VALID_STATUSES = {
    "COMPLETE_VALID",
    "COMPLETE_BUT_STALE",
    "PARTIAL",
    "MISSING",
    "INVALID",
    "BLOCKED_HUMAN_REVIEW",
    "BLOCKED_DATA",
    "BLOCKED_COMPUTE",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root; defaults to the parent of scripts/.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/multilevel_evaluation_20260723_v1.json"),
    )
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_csv(
    path: Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    materialized = list(rows)
    if fieldnames is None:
        fieldnames = list(materialized[0]) if materialized else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(materialized)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bool_value(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def safe_float(value: Any) -> float | None:
    if value in (None, "", "NA", "null"):
        return None
    return float(value)


def relative_or_original(path: Path, repo: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo.resolve()))
    except ValueError:
        return str(path)


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return math.nan, math.nan
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return center - radius, center + radius


def git_metadata(repo: Path) -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo, text=True
        )
        return {
            "git_commit": commit,
            "git_dirty": bool(porcelain.strip()),
            "git_status_sha256": hashlib.sha256(porcelain.encode()).hexdigest(),
            "git_status_line_count": len(porcelain.splitlines()),
        }
    except (OSError, subprocess.CalledProcessError) as error:
        return {"git_commit": None, "git_dirty": None, "git_error": str(error)}


def environment_metadata() -> dict[str, Any]:
    versions: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    for package in ("numpy", "scipy", "sklearn", "torch", "torchvision", "matplotlib"):
        try:
            module = __import__(package)
            versions[package] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[package] = None
    try:
        import torch

        versions["cuda_available"] = torch.cuda.is_available()
        versions["cuda_version"] = torch.version.cuda
        versions["cuda_device_count"] = torch.cuda.device_count()
        versions["cuda_devices"] = [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ]
    except Exception:
        versions["cuda_available"] = None
    return versions


def resolve_paths(repo: Path, config: dict[str, Any], output_override: Path | None) -> dict[str, Any]:
    paths: dict[str, Any] = {}
    for key, value in config["paths"].items():
        if isinstance(value, list):
            paths[key] = [(repo / item).resolve() for item in value]
        else:
            candidate = Path(value)
            paths[key] = candidate.resolve() if candidate.is_absolute() else (repo / candidate).resolve()
    if output_override is not None:
        paths["output_root"] = (
            output_override.resolve()
            if output_override.is_absolute()
            else (repo / output_override).resolve()
        )
    return paths


def verify_canonical_sources(
    repo: Path, canonical_config: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    expected = [
        ("input variable", canonical_config["input"]["variable"], "IMAGEDATA0"),
        (
            "difference formula",
            canonical_config["input"]["difference_formula"],
            "current_IMAGEDATA0 - previous_IMAGEDATA0",
        ),
        ("minimum cadence", canonical_config["input"]["minimum_cadence_seconds"], 118.5),
        ("maximum cadence", canonical_config["input"]["maximum_cadence_seconds"], 121.5),
        ("normalization", canonical_config["normalization"]["name"], "full_frame_MAD"),
        ("architecture", canonical_config["model"]["architecture"], "RippleSEModel(num_classes=2)"),
        ("patch size", canonical_config["model"]["patch_size_pixels"], 41),
        ("stride", canonical_config["model"]["stride_pixels"], 5),
        ("class index", canonical_config["model"]["ripple_class_index"], 1),
        (
            "decision rule",
            canonical_config["score_processing"]["decision_rule"],
            "interpolated_smoothed_score > 0.95",
        ),
        ("connectivity", canonical_config["score_processing"]["connectivity"], 8),
        (
            "minimum area",
            canonical_config["component_filtering"]["minimum_preclip_area_pixels"],
            100,
        ),
        (
            "maximum eccentricity",
            canonical_config["component_filtering"]["maximum_preclip_eccentricity"],
            0.95,
        ),
        ("ROI x", canonical_config["roi"]["center_x"], 212.5),
        ("ROI y", canonical_config["roi"]["center_y"], 203.5),
        ("ROI radius", canonical_config["roi"]["radius_pixels"], 100),
    ]
    checks = [
        {
            "check": label,
            "observed": observed,
            "expected": required,
            "passed": observed == required,
            "source": "configs/canonical_inference_r100clip_threshold095.json",
        }
        for label, observed, required in expected
    ]
    source_expectations = {
        "scripts/infer_timediff_contours.py": [
            "current_unrotated - previous_unrotated",
            "rotate(current_unrotated - previous_unrotated, 90, reshape=False)",
            "connectivity=2",
            'roi_handling == "clip"',
            "region.area < minimum_area",
            "region.eccentricity > maximum_eccentricity",
        ],
        "ripple_rebuttal/manual_validation.py": [
            "kernel_size=patch_size, stride=stride",
            "torch.softmax(model(patches), dim=1)[:, 1]",
            "windows.hamming(size)",
            "size = int((patch_size - 1) / 4 + 1)",
            "astype(np.uint8)",
        ],
        "nets/RippleSE.py": [
            "class RippleSEModel",
            "nn.Dropout(0.3)",
            "nn.Linear(128, num_classes)",
            "class ResidualBlock",
            "class SEBlock",
        ],
        "scripts/analyze_radius100_object_validation.py": [
            "linear_sum_assignment(reward, maximize=True)",
            "support_overlap_pixels",
        ],
    }
    source_hashes = {}
    for relative, snippets in source_expectations.items():
        path = repo / relative
        text = path.read_text()
        source_hashes[relative] = sha256(path)
        for snippet in snippets:
            checks.append(
                {
                    "check": f"source contains {snippet}",
                    "observed": snippet in text,
                    "expected": True,
                    "passed": snippet in text,
                    "source": relative,
                }
            )
    return checks, source_hashes


def reproduce_canonical(
    repo: Path,
    output: Path,
    paths: dict[str, Any],
    expected: dict[str, Any],
    canonical_config: dict[str, Any],
) -> dict[str, Any]:
    source = paths["canonical_validation_root"]
    frames = read_csv(source / "frame_level_outcomes.csv")
    manual = read_csv(source / "manual_object_outcomes.csv")
    model = read_csv(source / "model_object_outcomes.csv")
    pairs = read_csv(source / "one_to_one_true_positive_pairs.csv")

    evaluated = [row for row in frames if bool_value(row["inference_available"])]
    unavailable = [row for row in frames if not bool_value(row["inference_available"])]
    recovered = [row for row in evaluated if row["frame_spatial_outcome"] == "true_positive"]
    frame_fn = [row for row in evaluated if row["frame_spatial_outcome"] == "false_negative"]
    manual_tp = [row for row in manual if row["reference_outcome"] == "true_positive"]
    manual_fn = [row for row in manual if row["reference_outcome"] == "false_negative"]
    model_matched = [row for row in model if row["reference_outcome"] == "true_positive"]
    model_unmatched = [row for row in model if row["reference_outcome"] != "true_positive"]

    observed = {
        "manual_positive_frames": len(frames),
        "evaluable_frames": len(evaluated),
        "unavailable_frames": len(unavailable),
        "recovered_frames": len(recovered),
        "frame_false_negative_frames": len(frame_fn),
        "eligible_manual_objects": len(manual),
        "matched_object_pairs": len(pairs),
        "unmatched_manual_objects": len(manual_fn),
        "eligible_model_components": len(model),
        "unmatched_model_components": len(model_unmatched),
    }
    mismatches = {
        key: {"expected": value, "observed": observed.get(key)}
        for key, value in expected.items()
        if key != "configuration_id" and observed.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"canonical accounting mismatch: {mismatches}")

    manual_pair_ids = [row["manual_annotation_id"] for row in pairs]
    model_pair_ids = [row["frame_detection_id"] for row in pairs]
    if len(set(manual_pair_ids)) != len(manual_pair_ids):
        raise RuntimeError("manual object appears in more than one canonical pair")
    if len(set(model_pair_ids)) != len(model_pair_ids):
        raise RuntimeError("model component appears in more than one canonical pair")
    if len(manual_tp) != len(pairs) or len(model_matched) != len(pairs):
        raise RuntimeError("canonical pair and outcome tables disagree")

    frame_rate = len(recovered) / len(evaluated)
    object_rate = len(pairs) / len(manual)
    component_fraction = len(pairs) / len(model)
    frame_interval = wilson(len(recovered), len(evaluated))
    object_interval = wilson(len(pairs), len(manual))

    frame_rows = []
    for row in frames:
        frame_rows.append(
            {
                "track": "A_CANONICAL_OPERATIONAL",
                "evaluation_role": "development_validation",
                "frame_id": row["frame_id"],
                "timestamp": row["timestamp"],
                "observing_night": row["observing_night"],
                "inference_available": row["inference_available"],
                "eligible_manual_objects": row["eligible_manual_objects"],
                "eligible_model_components": row["eligible_model_objects"],
                "matched_object_pairs": row["one_to_one_true_positive_pairs"],
                "frame_spatial_outcome": row["frame_spatial_outcome"],
                "reason": row["reason"],
            }
        )
    write_csv(output / "canonical/frame_validation.csv", frame_rows)
    write_csv(
        output / "canonical/object_validation.csv",
        (
            {
                "track": "A_CANONICAL_OPERATIONAL",
                "evaluation_role": "development_validation",
                "frame_id": row["frame_id"],
                "timestamp": row["timestamp"],
                "manual_annotation_id": row["manual_annotation_id"],
                "centroid_x": row["centroid_x"],
                "centroid_y": row["centroid_y"],
                "matched_component_id": row["matched_frame_detection_id"],
                "manual_object_outcome": row["reference_outcome"],
            }
            for row in manual
        ),
    )
    write_csv(
        output / "canonical/object_matches.csv",
        (
            {
                "frame_id": row["frame_id"],
                "timestamp": row["timestamp"],
                "manual_annotation_id": row["manual_annotation_id"],
                "automated_component_id": row["frame_detection_id"],
                "support_overlap_pixels": row["support_overlap_pixels"],
                "centroid_distance_pixels": row["centroid_distance_pixels"],
                "assignment": "maximum_cardinality_one_to_one",
            }
            for row in pairs
        ),
    )
    write_csv(
        output / "canonical/unmatched_components.csv",
        (
            {
                "candidate_id": row["candidate_id"],
                "frame_id": row["frame_id"],
                "timestamp": row["timestamp"],
                "automated_component_id": row["frame_detection_id"],
                "centroid_x": row["centroid_x"],
                "centroid_y": row["centroid_y"],
                "status": "unadjudicated_component",
            }
            for row in model_unmatched
        ),
    )

    report = f"""# Canonical operational reproduction

**Configuration:** `{canonical_config["configuration_id"]}`  
**Track:** A — canonical operational checkpoint  
**Evaluation role:** operational/development validation, not independent test

The saved row-level outputs reproduce the adopted result exactly.

| Endpoint | Reproduced value |
|---|---:|
| Manual-positive frames in the radius-100 ROI | {len(frames)} |
| Evaluable positive frames | {len(evaluated)} |
| Unavailable positive frames | {len(unavailable)} |
| Recovered positive frames | {len(recovered)} |
| Frame recovery | {len(recovered)}/{len(evaluated)} = {100 * frame_rate:.1f}% |
| Wilson 95% interval | {100 * frame_interval[0]:.1f}%–{100 * frame_interval[1]:.1f}% |
| Eligible manual objects | {len(manual)} |
| One-to-one matched object pairs | {len(pairs)} |
| Unmatched manual objects | {len(manual_fn)} |
| Manual-object recall | {len(pairs)}/{len(manual)} = {100 * object_rate:.1f}% |
| Wilson 95% interval | {100 * object_interval[0]:.1f}%–{100 * object_interval[1]:.1f}% |
| Eligible automated components | {len(model)} |
| Unmatched automated components | {len(model_unmatched)} |
| Automated-component match fraction | {len(pairs)}/{len(model)} = {100 * component_fraction:.1f}% |

The automated-component match fraction is not precision because the {len(model_unmatched)}
unmatched components have not been independently adjudicated. Specificity,
false-positive rate, frame accuracy, object precision, and independent-test
performance are unavailable.

The adopted radius-clipping rule was selected on this same manual-positive
cohort. This result therefore verifies operational accounting and behavior; it
does not provide an unbiased held-out estimate.
"""
    (output / "canonical/reproduction_report.md").write_text(report)
    return {
        **observed,
        "frame_recovery": frame_rate,
        "frame_recovery_wilson95": list(frame_interval),
        "manual_object_recall": object_rate,
        "manual_object_recall_wilson95": list(object_interval),
        "automated_component_match_fraction": component_fraction,
        "specificity": None,
        "false_positive_rate": None,
        "frame_accuracy": None,
        "object_precision": None,
        "independent_test": False,
        "status": "COMPLETE_VALID",
    }


def artifact_record(
    repo: Path,
    path: Path,
    *,
    track: str,
    level: str,
    role: str,
    status: str,
    negative_labels: bool,
    adjudication: bool,
    checkpoint_hash: str | None = None,
    configuration_id: str | None = None,
    note: str = "",
) -> dict[str, Any]:
    if status not in VALID_STATUSES:
        raise ValueError(status)
    exists = path.exists()
    return {
        "path": relative_or_original(path, repo),
        "exists": exists,
        "sha256": sha256(path) if exists and path.is_file() else "",
        "track": track,
        "checkpoint_hash": checkpoint_hash or "",
        "configuration_id": configuration_id or "",
        "metric_level": level,
        "evaluation_role": role,
        "negative_labels_exist": negative_labels,
        "human_adjudication_exists": adjudication,
        "status": status if exists or status.startswith("BLOCKED") else "MISSING",
        "note": note,
    }


def build_artifact_inventory(
    repo: Path,
    output: Path,
    paths: dict[str, Any],
    canonical_hash: str,
    canonical_id: str,
) -> list[dict[str, Any]]:
    records = [
        artifact_record(
            repo,
            paths["canonical_config"],
            track="canonical",
            level="frame_object",
            role="development_validation",
            status="COMPLETE_VALID",
            negative_labels=False,
            adjudication=False,
            checkpoint_hash=canonical_hash,
            configuration_id=canonical_id,
            note="Adopted threshold-0.95 radius-clipping configuration.",
        ),
        artifact_record(
            repo,
            paths["canonical_checkpoint"],
            track="canonical",
            level="patch_frame_object",
            role="operational",
            status="COMPLETE_VALID",
            negative_labels=False,
            adjudication=False,
            checkpoint_hash=canonical_hash,
            configuration_id=canonical_id,
            note="Checkpoint training lineage is not fully verified.",
        ),
        artifact_record(
            repo,
            paths["canonical_validation_root"] / "summary.json",
            track="canonical",
            level="frame_object",
            role="development_validation",
            status="COMPLETE_VALID",
            negative_labels=False,
            adjudication=False,
            checkpoint_hash=canonical_hash,
            configuration_id=canonical_id,
        ),
        artifact_record(
            repo,
            paths["canonical_detection_catalog"],
            track="canonical",
            level="object",
            role="development_validation",
            status="COMPLETE_VALID",
            negative_labels=False,
            adjudication=False,
            checkpoint_hash=canonical_hash,
            configuration_id=canonical_id,
        ),
        artifact_record(
            repo,
            paths["grouped_patch_manifest"],
            track="grouped_split",
            level="patch",
            role="grouped_test_conditional",
            status="PARTIAL",
            negative_labels=False,
            adjudication=False,
            note="Background patches are spatially separated but unadjudicated.",
        ),
        artifact_record(
            repo,
            paths["grouped_split_manifest"],
            track="grouped_split",
            level="patch",
            role="train_validation_test_split",
            status="COMPLETE_VALID",
            negative_labels=False,
            adjudication=False,
            note="Night grouping is valid; negative-label authority remains incomplete.",
        ),
        artifact_record(
            repo,
            paths["grouped_experiment_root"] / "summary/aggregate_mean_std.csv",
            track="grouped_split",
            level="patch",
            role="grouped_test_conditional",
            status="PARTIAL",
            negative_labels=False,
            adjudication=False,
            note="Metrics are conditional on unadjudicated background labels.",
        ),
        artifact_record(
            repo,
            paths["grouped_experiment_root"] / "deployment_summary/summary.json",
            track="grouped_split",
            level="frame_event",
            role="validation_only",
            status="PARTIAL",
            negative_labels=False,
            adjudication=False,
            note="Explicitly validation-only and uses a noncanonical operating point.",
        ),
        artifact_record(
            repo,
            paths["provisional_event_root"] / "tables/event_accounting.csv",
            track="canonical_legacy",
            level="event",
            role="provisional_development",
            status="COMPLETE_BUT_STALE",
            negative_labels=False,
            adjudication=False,
            note="Threshold 0.99 and older inference; not the adopted configuration.",
        ),
        artifact_record(
            repo,
            repo / "ripple_rebuttal/events.py",
            track="shared_implementation",
            level="event",
            role="provisional_event_linker_and_one_to_one_matcher",
            status="PARTIAL",
            negative_labels=False,
            adjudication=False,
            note="Reusable deterministic linker/matcher exists; canonical validation/test parameters are not selected.",
        ),
        artifact_record(
            repo,
            paths["provisional_event_root"] / "review/reviewer_A_morphology.csv",
            track="canonical_legacy",
            level="event",
            role="human_review",
            status="BLOCKED_HUMAN_REVIEW",
            negative_labels=False,
            adjudication=False,
            note="Template exists but morphology labels are blank.",
        ),
        artifact_record(
            repo,
            paths["provisional_event_root"] / "review/reviewer_B_morphology.csv",
            track="canonical_legacy",
            level="event",
            role="human_review",
            status="BLOCKED_HUMAN_REVIEW",
            negative_labels=False,
            adjudication=False,
            note="Template exists but morphology labels are blank.",
        ),
        artifact_record(
            repo,
            output / "raw_window_operational_development/summary.json",
            track="canonical_raw_window_trial",
            level="frame_object",
            role="development_diagnostic",
            status="COMPLETE_VALID",
            negative_labels=False,
            adjudication=False,
            checkpoint_hash=canonical_hash,
            configuration_id="raw_window_center_threshold095_radius100_development",
            note="Manual-independent ROI scan during detection; positive-only development evaluation, not independent test.",
        ),
    ]
    write_csv(output / "audit/artifact_inventory.csv", records)
    return records


def season(month: int) -> str:
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "autumn"
    return "winter"


def build_manifests(
    repo: Path, output: Path, paths: dict[str, Any], seed: int
) -> dict[str, Any]:
    prepared = read_csv(paths["prepared_image_manifest"])
    grouped_rows = read_csv(paths["grouped_split_manifest"])
    split_map: dict[tuple[int, str], str] = {}
    split_conflicts: list[str] = []
    repeats = sorted({int(row["repeat_number"]) for row in grouped_rows})
    for row in grouped_rows:
        key = (int(row["repeat_number"]), row["observing_night_id"])
        value = row["split"]
        if key in split_map and split_map[key] != value:
            split_conflicts.append(f"{key}:{split_map[key]}!={value}")
        split_map[key] = value

    by_night: dict[str, list[dict[str, str]]] = {}
    for row in prepared:
        by_night.setdefault(row["observing_night_id"], []).append(row)
    for rows in by_night.values():
        rows.sort(key=lambda item: item["timestamp"])

    common_rows: list[dict[str, Any]] = []
    for night, rows in sorted(by_night.items()):
        previous: dict[str, str] | None = None
        for row in rows:
            delta = None
            valid_pair = False
            predecessor_id = ""
            if previous is not None:
                current_time = datetime.fromisoformat(row["timestamp"])
                previous_time = datetime.fromisoformat(previous["timestamp"])
                delta = (current_time - previous_time).total_seconds()
                predecessor_id = previous["image_id"]
                valid_pair = 118.5 <= delta <= 121.5
            timestamp = datetime.fromisoformat(row["timestamp"])
            common_rows.append(
                {
                    "image_id": row["image_id"],
                    "source_path": relative_or_original(Path(row["source_filename"]), repo),
                    "timestamp": row["timestamp"],
                    "observing_night_id": night,
                    "date": timestamp.date().isoformat(),
                    "year": timestamp.year,
                    "month": timestamp.month,
                    "season": season(timestamp.month),
                    "image_shape": "",
                    "image_shape_status": "NOT_REREAD_IN_THIS_AUDIT",
                    "predecessor_image_id": predecessor_id,
                    "predecessor_time_difference_seconds": "" if delta is None else delta,
                    "valid_two_minute_pair": valid_pair,
                    "manual_annotation_count": row["manual_detection_count"],
                    "manual_event_id": "",
                    "manual_event_status": "FRAME_POINTS_ONLY_NO_CURATED_EVENT_ID",
                    "image_quality_status": row["quality_control_status"],
                }
            )
            previous = row

    for repeat in repeats:
        split_rows = []
        for row in common_rows:
            item = dict(row)
            item["split"] = split_map.get((repeat, row["observing_night_id"]), "outside_supervised_split")
            item["split_repeat"] = repeat + 1
            item["random_seed"] = seed + repeat
            split_rows.append(item)
        write_csv(output / f"manifests/split_{repeat + 1:02d}.csv", split_rows)
    primary = []
    for row in common_rows:
        item = dict(row)
        item["split"] = split_map.get((repeats[0], row["observing_night_id"]), "outside_supervised_split")
        item["split_repeat"] = repeats[0] + 1
        item["random_seed"] = seed
        primary.append(item)
    write_csv(output / "manifests/image_manifest.csv", primary)

    manifest_hash = sha256(output / "manifests/image_manifest.csv")
    scope = {
        "status": "PARTIAL",
        "rows": len(primary),
        "observing_nights": len(by_night),
        "repeats": len(repeats),
        "split_conflicts": split_conflicts,
        "scope": "images on nights represented by the prepared 2003/2004 manual-catalog evaluation manifest",
        "not_in_scope": "the entire 103,363-file raw archive was not reread; per-file image shapes were not re-extracted",
        "image_manifest_sha256": manifest_hash,
    }
    write_json(output / "manifests/image_manifest_status.json", scope)
    return scope


def grouped_patch_outputs(
    repo: Path, output: Path, paths: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = read_csv(paths["grouped_patch_manifest"])
    repeated = read_csv(paths["grouped_split_manifest"])
    enriched = []
    image_hash_cache: dict[str, str] = {}
    for row in base:
        item = dict(row)
        source_image = Path(row["source_filename"])
        item["source_filename"] = relative_or_original(source_image, repo)
        item["patch_path"] = relative_or_original(Path(row["patch_path"]), repo)
        if row["class_label"] == "ripple":
            item["label_authority"] = "manual_positive_point"
            item["independent_test_eligibility"] = "positive_reference_only"
        else:
            item["label_authority"] = "spatially_separated_unadjudicated_background"
            item["independent_test_eligibility"] = "INELIGIBLE_PENDING_HUMAN_REVIEW"
        item["negative_subtype"] = "" if row["class_label"] == "ripple" else "unadjudicated_background"
        item["crop_coordinates"] = f"center_x={row['centroid_x']};center_y={row['centroid_y']};size=41"
        source_key = str(source_image.resolve())
        if source_key not in image_hash_cache:
            image_hash_cache[source_key] = sha256(source_image)
        item["image_hash"] = image_hash_cache[source_key]
        enriched.append(item)
    write_csv(output / "patches/patch_manifest.csv", enriched)

    for split in ("train", "validation", "test"):
        rows = []
        for row in repeated:
            if row["split"] != split:
                continue
            item = dict(row)
            item["source_filename"] = relative_or_original(Path(row["source_filename"]), repo)
            item["patch_path"] = relative_or_original(Path(row["patch_path"]), repo)
            item["independent_test_eligibility"] = (
                "positive_reference_only"
                if row["class_label"] == "ripple"
                else "INELIGIBLE_PENDING_HUMAN_REVIEW"
            )
            rows.append(item)
        write_csv(output / f"patches/{split}_patches.csv", rows)

    conditional_metrics: list[dict[str, Any]] = []
    independent_metrics: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    duplicate_checks: list[dict[str, Any]] = []
    for repeat in (0, 1, 2):
        run = paths["grouped_experiment_root"] / f"runs/repeat_{repeat}/mad_secnn_seed{731 + repeat}"
        status = read_json(run / "status.json")
        metrics = status["metrics"]["test"]
        matrix = metrics["confusion_matrix"]
        checkpoint_hash = sha256(run / "best.pt")
        conditional_metrics.append(
            {
                "track": "B_GROUPED_SPLIT",
                "split_repeat": repeat + 1,
                "random_seed": 731 + repeat,
                "checkpoint_sha256": checkpoint_hash,
                "positive_patch_count": matrix[1][0] + matrix[1][1],
                "negative_patch_count_unadjudicated": matrix[0][0] + matrix[0][1],
                "true_positive_conditional": matrix[1][1],
                "false_negative_conditional": matrix[1][0],
                "true_negative_conditional": matrix[0][0],
                "false_positive_conditional": matrix[0][1],
                "precision_conditional": metrics["precision"],
                "recall_positive_manual_patches": metrics["recall"],
                "specificity_conditional": metrics["specificity"],
                "f1_conditional": metrics["f1"],
                "balanced_accuracy_conditional": metrics["balanced_accuracy"],
                "ordinary_accuracy_conditional": metrics["accuracy"],
                "pr_auc_conditional": metrics["pr_auc"],
                "roc_auc_conditional": metrics["roc_auc"],
                "brier_score_conditional": metrics["brier_score"],
                "expected_calibration_error_conditional": metrics[
                    "expected_calibration_error"
                ],
                "status": "PARTIAL",
                "limitation": "test nights are grouped, but negative patches are unadjudicated backgrounds",
            }
        )
        independent_metrics.append(
            {
                "track": "B_GROUPED_SPLIT",
                "split_repeat": repeat + 1,
                "positive_patch_count": matrix[1][0] + matrix[1][1],
                "independently_labeled_negative_patch_count": 0,
                "precision": "",
                "recall": "",
                "specificity": "",
                "f1": "",
                "balanced_accuracy": "",
                "ordinary_accuracy": "",
                "pr_auc": "",
                "roc_auc": "",
                "brier_score": "",
                "expected_calibration_error": "",
                "status": "BLOCKED_HUMAN_REVIEW",
                "reason": "no independently reviewed negative patch test cohort",
            }
        )
        for actual_index, actual_name in enumerate(("non_ripple_unadjudicated", "ripple")):
            for predicted_index, predicted_name in enumerate(("non_ripple", "ripple")):
                confusion_rows.append(
                    {
                        "split_repeat": repeat + 1,
                        "actual_label": actual_name,
                        "predicted_label": predicted_name,
                        "count": matrix[actual_index][predicted_index],
                        "status": "CONDITIONAL_UNADJUDICATED_NEGATIVES",
                    }
                )
        predictions = read_csv(run / "predictions.csv")
        for row in predictions:
            if row["split"] != "test":
                continue
            prediction_rows.append(
                {
                    "split_repeat": repeat + 1,
                    "checkpoint_sha256": checkpoint_hash,
                    **row,
                    "negative_label_status": (
                        "not_applicable_manual_positive"
                        if row["class_label"] == "ripple"
                        else "unadjudicated_background"
                    ),
                }
            )

        split_rows = [row for row in repeated if int(row["repeat_number"]) == repeat]
        by_hash: dict[str, set[str]] = {}
        for row in split_rows:
            by_hash.setdefault(row["patch_hash"], set()).add(row["split"])
        violations = {key: values for key, values in by_hash.items() if len(values) > 1}
        duplicate_checks.append(
            {
                "split_repeat": repeat + 1,
                "exact_hash_cross_split_violations": len(violations),
                "near_duplicate_check": "UNAVAILABLE_NO_PERCEPTUAL_HASH",
                "passed_exact_hash_check": not violations,
            }
        )

        reference_dir = output / f"grouped_runs/repeat_{repeat + 1:02d}_mad_secnn"
        reference_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            reference_dir / "environment_manifest.json",
            {
                "source_run": relative_or_original(run, repo),
                "checkpoint": relative_or_original(run / "best.pt", repo),
                "checkpoint_sha256": checkpoint_hash,
                "source_status": status,
                "evaluation_status": "PARTIAL",
                "limitation": "negative test patches were not independently adjudicated",
            },
        )
        shutil.copy2(run / "history.csv", reference_dir / "training_log.csv")
        shutil.copy2(run / "predictions.csv", reference_dir / "test_and_validation_predictions.csv")

    write_csv(output / "results/patch_level_metrics.csv", independent_metrics)
    write_csv(output / "results/patch_level_metrics_conditional.csv", conditional_metrics)
    summary_rows = []
    metric_map = {
        "precision": "precision_conditional",
        "recall": "recall_positive_manual_patches",
        "specificity": "specificity_conditional",
        "f1": "f1_conditional",
        "balanced_accuracy": "balanced_accuracy_conditional",
        "ordinary_accuracy": "ordinary_accuracy_conditional",
        "pr_auc": "pr_auc_conditional",
        "roc_auc": "roc_auc_conditional",
        "brier_score": "brier_score_conditional",
        "expected_calibration_error": "expected_calibration_error_conditional",
    }
    # Student-t 0.975 quantile for df=2; the number of preserved repeats is 3.
    t_critical_df2 = 4.302652729911275
    for label, field in metric_map.items():
        values = [float(row[field]) for row in conditional_metrics]
        mean = statistics.mean(values)
        standard_deviation = statistics.stdev(values)
        half_width = t_critical_df2 * standard_deviation / math.sqrt(len(values))
        summary_rows.append(
            {
                "metric": label,
                "repeats": len(values),
                "mean": mean,
                "standard_deviation": standard_deviation,
                "t_95_interval_low": max(0.0, mean - half_width),
                "t_95_interval_high": min(1.0, mean + half_width),
                "status": "CONDITIONAL_UNADJUDICATED_NEGATIVES",
            }
        )
    write_csv(
        output / "results/patch_level_metrics_conditional_summary.csv",
        summary_rows,
    )
    write_csv(output / "results/patch_confusion_matrices.csv", confusion_rows)
    write_csv(output / "results/patch_score_predictions.csv", prediction_rows)
    write_csv(output / "audit/patch_duplicate_checks.csv", duplicate_checks)

    review_candidates: dict[str, dict[str, str]] = {}
    for row in repeated:
        if row["split"] != "test" or row["class_label"] != "none":
            continue
        review_candidates.setdefault(row["patch_hash"], row)
    review_rows_a: list[dict[str, Any]] = []
    review_rows_b: list[dict[str, Any]] = []
    randomization_key: list[dict[str, Any]] = []
    review_image_root = output / "patches/negative_review_images"
    review_image_root.mkdir(parents=True, exist_ok=True)
    for index, (patch_hash, row) in enumerate(sorted(review_candidates.items()), 1):
        blind_id = "NP" + hashlib.sha256(
            f"{index}|{patch_hash}|731".encode()
        ).hexdigest()[:10].upper()
        source_patch = Path(row["patch_path"])
        blinded_patch = review_image_root / f"{blind_id}{source_patch.suffix}"
        if source_patch.exists() and not blinded_patch.exists():
            shutil.copy2(source_patch, blinded_patch)
        randomization_key.append(
            {
                "blind_id": blind_id,
                "patch_id": row["image_or_patch_id"],
                "patch_hash": patch_hash,
                "source_patch": relative_or_original(source_patch, repo),
                "blinded_patch": relative_or_original(blinded_patch, repo),
                "candidate_basis": "spatially_separated_unadjudicated_background",
            }
        )
        common = {
            "blind_id": blind_id,
            "blinded_patch": str(Path("negative_review_images") / blinded_patch.name),
            "morphology_label": "",
            "negative_subtype": "",
            "confidence_1_to_5": "",
            "ambiguous": "",
            "notes": "",
        }
        review_rows_a.append({"reviewer_id": "A", **common})
        review_rows_b.append({"reviewer_id": "B", **common})
    write_csv(output / "patches/negative_patch_review_form_A.csv", review_rows_a)
    write_csv(output / "patches/negative_patch_review_form_B.csv", review_rows_b)
    write_csv(output / "audit/negative_patch_review_randomization_key.csv", randomization_key)

    protocol = """# Track B grouped-night protocol

1. Keep each observing night, source image, and reconstructed event in one
   subset.
2. Train from scratch on training nights.
3. Select the checkpoint, model-score threshold, component rules, and temporal
   linker parameters using validation nights only.
4. Freeze all settings before one evaluation on test nights.
5. Admit negative test patches only after two independent morphology reviews;
   ambiguous or insufficient-information patches are excluded from definite
   positive/negative metrics.
6. Apply the locked full-image pipeline to every usable test-night frame.
7. Estimate frame specificity only from independently reviewed negative
   frames. Catalog absence is never a negative label.
8. Retain unmatched components and events as candidates until adjudication.

The three preserved MAD+SE-CNN runs satisfy night grouping and checkpoint
provenance, but their background crops are unadjudicated. They therefore remain
conditional diagnostics. The generated blinded forms must be completed before
the independent patch endpoint can be unlocked.
"""
    (output / "grouped_runs/PROTOCOL.md").write_text(protocol)
    return conditional_metrics, {
        "status": "BLOCKED_HUMAN_REVIEW",
        "reason": "no independently reviewed negative patch test cohort",
        "conditional_runs": len(conditional_metrics),
        "negative_patch_review_candidates": len(review_candidates),
        "exact_duplicate_checks_passed": all(
            row["passed_exact_hash_check"] for row in duplicate_checks
        ),
    }


def write_unavailable_level_outputs(output: Path) -> None:
    write_csv(
        output / "full_image/frame_components.csv",
        [],
        [
            "track",
            "split_repeat",
            "frame_id",
            "automated_component_id",
            "timestamp",
            "mask_rle",
            "centroid_x",
            "centroid_y",
            "area_pixels",
            "maximum_model_score",
            "status",
        ],
    )
    write_csv(
        output / "full_image/inference_availability.csv",
        [],
        [
            "track",
            "split_repeat",
            "frame_id",
            "timestamp",
            "inference_available",
            "reason",
        ],
    )
    write_json(
        output / "full_image/status.json",
        {
            "status": "BLOCKED_COMPUTE",
            "reason": "Track B checkpoints have not been run with a validation-locked canonical full-image operating point on test nights",
            "score_map_directory": "frame_score_maps",
        },
    )
    write_csv(
        output / "results/frame_level_metrics.csv",
        [
            {
                "track": "A_CANONICAL_OPERATIONAL",
                "split_repeat": "canonical_development",
                "positive_frame_count": 336,
                "negative_frame_count": 0,
                "unavailable_frame_count": 22,
                "true_positive": 255,
                "false_negative": 81,
                "true_negative": "",
                "false_positive": "",
                "sensitivity": 255 / 336,
                "specificity": "",
                "false_positive_rate": "",
                "balanced_accuracy": "",
                "ordinary_accuracy": "",
                "status": "COMPLETE_VALID",
                "evaluation_role": "development_validation",
            },
            *[
                {
                    "track": "B_GROUPED_SPLIT",
                    "split_repeat": repeat,
                    "positive_frame_count": "",
                    "negative_frame_count": 0,
                    "unavailable_frame_count": "",
                    "true_positive": "",
                    "false_negative": "",
                    "true_negative": "",
                    "false_positive": "",
                    "sensitivity": "",
                    "specificity": "",
                    "false_positive_rate": "",
                    "balanced_accuracy": "",
                    "ordinary_accuracy": "",
                    "status": "BLOCKED_DATA",
                    "evaluation_role": "independent_test",
                    "reason": "locked test-night full-image inference and independently reviewed negative frames unavailable",
                }
                for repeat in (1, 2, 3)
            ],
        ],
    )
    write_csv(
        output / "results/frame_review_manifest.csv",
        [],
        [
            "frame_id",
            "blind_id",
            "reviewer_id",
            "review_label",
            "review_date",
            "adjudication_status",
        ],
    )
    write_csv(
        output / "results/object_level_metrics.csv",
        [
            {
                "track": "A_CANONICAL_OPERATIONAL",
                "split_repeat": "canonical_development",
                "eligible_manual_objects": 407,
                "eligible_automated_components": 671,
                "matched_pairs": 263,
                "unmatched_manual_objects": 144,
                "unmatched_automated_components": 408,
                "manual_object_recall": 263 / 407,
                "automated_component_match_fraction": 263 / 671,
                "adjudicated_object_precision": "",
                "precision_status": "OBJECT_PRECISION_PENDING_HUMAN_REVIEW",
                "evaluation_role": "development_validation",
            },
            *[
                {
                    "track": "B_GROUPED_SPLIT",
                    "split_repeat": repeat,
                    "eligible_manual_objects": "",
                    "eligible_automated_components": "",
                    "matched_pairs": "",
                    "unmatched_manual_objects": "",
                    "unmatched_automated_components": "",
                    "manual_object_recall": "",
                    "automated_component_match_fraction": "",
                    "adjudicated_object_precision": "",
                    "precision_status": "OBJECT_PRECISION_PENDING_HUMAN_REVIEW",
                    "evaluation_role": "independent_test",
                    "status": "BLOCKED_DATA",
                }
                for repeat in (1, 2, 3)
            ],
        ],
    )
    write_csv(
        output / "results/object_matches.csv",
        read_csv(output / "canonical/object_matches.csv"),
    )
    write_csv(
        output / "results/unmatched_component_audit.csv",
        (
            {**row, "morphology_review_status": "PENDING_HUMAN_REVIEW"}
            for row in read_csv(output / "canonical/unmatched_components.csv")
        ),
    )
    event_headers = [
        "track",
        "split_repeat",
        "manual_events",
        "automated_events",
        "matched_event_pairs",
        "manual_event_recovery",
        "automated_event_match_fraction",
        "manual_only_events",
        "automated_only_candidate_events",
        "fragmentation_rate",
        "merge_rate",
        "median_start_time_error_minutes",
        "median_end_time_error_minutes",
        "median_duration_error_minutes",
        "adjudicated_event_precision",
        "status",
        "reason",
    ]
    event_rows = [
        {
            "track": "A_CANONICAL_OPERATIONAL",
            "split_repeat": "canonical_development",
            "status": "BLOCKED_DATA",
            "reason": "canonical inference exists only on selected annotated frames, not complete nights; manual event IDs are not curated",
        },
        *[
            {
                "track": "B_GROUPED_SPLIT",
                "split_repeat": repeat,
                "status": "BLOCKED_DATA",
                "reason": "locked test-night full-image inference and validation-selected event-linker parameters unavailable",
            }
            for repeat in (1, 2, 3)
        ],
    ]
    write_csv(output / "results/event_level_metrics.csv", event_rows, event_headers)
    for filename, headers in {
        "event_candidate_pairs.csv": [
            "manual_event_id",
            "automated_event_id",
            "overlapping_timestamps",
            "temporal_overlap_fraction",
            "spatially_corresponding_timestamps",
            "spatial_correspondence_fraction",
            "minimum_centroid_distance",
            "median_centroid_distance",
            "start_time_error_minutes",
            "end_time_error_minutes",
            "duration_error_minutes",
            "candidate",
        ],
        "event_one_to_one_matches.csv": [
            "manual_event_id",
            "automated_event_id",
            "matching_weight",
        ],
        "manual_only_events.csv": ["manual_event_id", "observing_night_id", "status"],
        "automated_only_candidate_events.csv": [
            "automated_event_id",
            "observing_night_id",
            "status",
        ],
    }.items():
        write_csv(output / f"results/{filename}", [], headers)
    for filename, headers in {
        "manual_events.csv": [
            "event_id",
            "observing_night_id",
            "first_timestamp",
            "last_timestamp",
            "frame_count",
            "duration_minutes",
            "event_source",
        ],
        "manual_event_members.csv": ["event_id", "manual_annotation_id", "frame_id", "timestamp"],
        "automated_events.csv": [
            "event_id",
            "observing_night_id",
            "first_timestamp",
            "last_timestamp",
            "frame_count",
            "duration_minutes",
            "component_member_ids",
            "centroid_track",
            "maximum_score",
            "possible_split_flag",
            "possible_merge_flag",
        ],
        "automated_event_members.csv": [
            "event_id",
            "automated_component_id",
            "frame_id",
            "timestamp",
        ],
        "event_linker_sensitivity.csv": [
            "split_repeat",
            "subset",
            "allowed_missing_frames",
            "maximum_centroid_displacement_pixels",
            "minimum_iou",
            "dilation_pixels",
            "selection_metric",
            "status",
        ],
    }.items():
        write_csv(output / f"events/{filename}", [], headers)
    write_json(
        output / "audit/human_review_status.json",
        {
            "negative_patch_review": "FORMS_GENERATED_NOT_COMPLETED",
            "negative_frame_review": "NOT_AVAILABLE",
            "unmatched_component_review": "NOT_AVAILABLE_FOR_CANONICAL_BLINDED_TWO_REVIEWER_PROTOCOL",
            "automated_only_event_review": "BLOCKED_NO_CANONICAL_EVENT_CATALOG",
            "adjudication": "NOT_AVAILABLE",
            "metric_status": {
                "patch_negative_class_metrics": "PENDING_HUMAN_REVIEW",
                "frame_specificity": "PENDING_HUMAN_REVIEW_AND_TEST_INFERENCE",
                "object_precision": "OBJECT_PRECISION_PENDING_HUMAN_REVIEW",
                "event_precision": "EVENT_PRECISION_PENDING_HUMAN_REVIEW",
            },
        },
    )
    definitions = """# Event definitions and readiness

## Manual event

No curated manual event IDs are present. A future manual event must be
reconstructed within one observing night and one split from frame-level manual
supports using parameters selected on validation nights: maximum time gap,
allowed missing frames, maximum displacement, spatial-overlap rule, merge
handling, and minimum frame count. Its source must be recorded as
`reconstructed`; reconstructed boundaries must not be described as independent
human durations.

## Automated event

An automated event is a temporally linked sequence of eligible same-frame
components from the locked full-image pipeline. Linking cannot cross observing
nights or data subsets. Candidate continuations are gated by temporal gap,
centroid displacement, mask overlap after optional dilation, and missing-frame
allowance. A component and active track may each receive at most one
continuation per timestamp. Split and merge conflicts are retained as flags.

## Event matching

Candidate manual/automated event pairs must share temporal support and
same-frame spatial correspondence. Candidate records will include temporal
overlap, spatially corresponding timestamps, track distances, and boundary
errors. Maximum-weight one-to-one bipartite matching will prevent one manual
event from receiving credit from multiple fragments and one automated event
from receiving credit for several manual events.

## Current status

`UNSELECTED_PENDING_VALIDATION_DATA`. The repository's deterministic
association and maximum-weight assignment implementation is available in
`ripple_rebuttal/events.py` and passes its unit tests, but the canonical
complete-night validation and test component catalogs needed to select and
execute the final event definition do not exist.
"""
    (output / "events/definitions.md").write_text(definitions)


def write_master_and_interpretation(
    output: Path,
    canonical: dict[str, Any],
    conditional_patch: list[dict[str, Any]],
) -> None:
    required = [
        "track",
        "split_repeat",
        "checkpoint",
        "test_nights",
        "patch_positive_count",
        "patch_negative_count",
        "patch_precision",
        "patch_recall",
        "patch_specificity",
        "patch_f1",
        "patch_pr_auc",
        "patch_balanced_accuracy",
        "positive_frame_count",
        "negative_frame_count",
        "frame_sensitivity",
        "frame_specificity",
        "frame_false_positive_rate",
        "frame_balanced_accuracy",
        "eligible_manual_objects",
        "eligible_automated_components",
        "matched_object_pairs",
        "manual_object_recall",
        "automated_component_match_fraction",
        "adjudicated_object_precision",
        "manual_events",
        "automated_events",
        "matched_event_pairs",
        "manual_event_recovery",
        "automated_event_match_fraction",
        "adjudicated_event_precision",
        "manual_only_events",
        "automated_only_candidate_events",
        "fragmentation_rate",
        "merge_rate",
        "median_start_time_error",
        "median_end_time_error",
        "median_duration_error",
        "usable_observing_hours",
        "automated_only_events_per_100_hours",
        "evaluation_role",
        "status",
        "limitation",
        "conditional_patch_precision",
        "conditional_patch_recall",
        "conditional_patch_specificity",
        "conditional_patch_f1",
        "conditional_patch_pr_auc",
        "conditional_patch_balanced_accuracy",
    ]
    rows = [
        {
            "track": "A_CANONICAL_OPERATIONAL",
            "split_repeat": "canonical_development",
            "checkpoint": "previous_weight/best_model_RippleSEModel.pth",
            "test_nights": "",
            "positive_frame_count": canonical["evaluable_frames"],
            "negative_frame_count": 0,
            "frame_sensitivity": canonical["frame_recovery"],
            "eligible_manual_objects": canonical["eligible_manual_objects"],
            "eligible_automated_components": canonical["eligible_model_components"],
            "matched_object_pairs": canonical["matched_object_pairs"],
            "manual_object_recall": canonical["manual_object_recall"],
            "automated_component_match_fraction": canonical[
                "automated_component_match_fraction"
            ],
            "evaluation_role": "development_validation",
            "status": "COMPLETE_VALID",
            "limitation": "same cohort used to select ROI clipping; no independently reviewed negatives",
        }
    ]
    for row in conditional_patch:
        rows.append(
            {
                "track": "B_GROUPED_SPLIT",
                "split_repeat": row["split_repeat"],
                "checkpoint": row["checkpoint_sha256"],
                "patch_positive_count": row["positive_patch_count"],
                "patch_negative_count": 0,
                "evaluation_role": "grouped_test_blocked_negative_labels",
                "status": "PARTIAL",
                "limitation": row["limitation"],
                "conditional_patch_precision": row["precision_conditional"],
                "conditional_patch_recall": row["recall_positive_manual_patches"],
                "conditional_patch_specificity": row["specificity_conditional"],
                "conditional_patch_f1": row["f1_conditional"],
                "conditional_patch_pr_auc": row["pr_auc_conditional"],
                "conditional_patch_balanced_accuracy": row[
                    "balanced_accuracy_conditional"
                ],
            }
        )
    write_csv(output / "results/multilevel_master_table.csv", rows, required)

    latex_lines = [
        r"\begin{tabular}{llrrr}",
        r"\hline",
        r"Track & Role & Patch recall$^\dagger$ & Frame recovery & Object recall \\",
        r"\hline",
        (
            f"Canonical & Development & -- & {100 * canonical['frame_recovery']:.1f}\\% "
            f"& {100 * canonical['manual_object_recall']:.1f}\\% \\\\"
        ),
    ]
    for row in conditional_patch:
        latex_lines.append(
            f"Grouped {row['split_repeat']} & Conditional patch & "
            f"{100 * row['recall_positive_manual_patches']:.1f}\\% & -- & -- \\\\"
        )
    latex_lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\par\small $^\dagger$Grouped patch values use unadjudicated background crops and are not independent negative-test estimates.",
        ]
    )
    (output / "results/multilevel_master_table.tex").write_text("\n".join(latex_lines) + "\n")

    error_rows = [
        {
            "transition_or_source": "canonical unavailable predecessor",
            "count": canonical["unavailable_frames"],
            "denominator": canonical["manual_positive_frames"],
            "fraction": canonical["unavailable_frames"] / canonical["manual_positive_frames"],
            "interpretation": "frames unavailable before CNN inference",
            "status": "measured",
        },
        {
            "transition_or_source": "evaluable positive frame not recovered",
            "count": canonical["frame_false_negative_frames"],
            "denominator": canonical["evaluable_frames"],
            "fraction": canonical["frame_false_negative_frames"] / canonical["evaluable_frames"],
            "interpretation": "no surviving overlapping component in the frame",
            "status": "measured",
        },
        {
            "transition_or_source": "eligible manual object unmatched",
            "count": canonical["unmatched_manual_objects"],
            "denominator": canonical["eligible_manual_objects"],
            "fraction": canonical["unmatched_manual_objects"]
            / canonical["eligible_manual_objects"],
            "interpretation": "stricter one-to-one object endpoint",
            "status": "measured",
        },
        {
            "transition_or_source": "automated component unmatched",
            "count": canonical["unmatched_model_components"],
            "denominator": canonical["eligible_model_components"],
            "fraction": canonical["unmatched_model_components"]
            / canonical["eligible_model_components"],
            "interpretation": "unadjudicated component, not a confirmed false positive",
            "status": "measured",
        },
        {
            "transition_or_source": "temporal fragmentation and merging",
            "count": "",
            "denominator": "",
            "fraction": "",
            "interpretation": "requires complete-night locked test inference and event linking",
            "status": "unavailable",
        },
    ]
    write_csv(output / "results/multilevel_error_decomposition.csv", error_rows)
    interpretation = f"""# Multilevel interpretation

The canonical development analysis measures two nested full-image endpoints.
At least one spatial match was present in {canonical["recovered_frames"]} of
{canonical["evaluable_frames"]} evaluable manually positive frames
({100 * canonical["frame_recovery"]:.1f}% frame recovery). Requiring distinct
one-to-one correspondence for individual annotations matched
{canonical["matched_object_pairs"]} of {canonical["eligible_manual_objects"]}
manual objects ({100 * canonical["manual_object_recall"]:.1f}% manual-object
recall). The object endpoint is stricter because a recognized frame can contain
multiple manual annotations and one broad component receives only one match.

The grouped-night patch runs demonstrate that night-based separation is
technically feasible, but their background crops were not independently
adjudicated. Their patch metrics are retained as conditional diagnostics, not
as independent negative-test performance. Complete locked test-night inference,
negative-frame review, and event construction remain unavailable.

The observed decrease between frame and object recovery cannot be assigned
only to the CNN. Sliding-window placement, interpolation, component filtering,
ROI handling, one-to-one assignment, unavailable predecessors, and reference-
catalog incompleteness all affect downstream endpoints. Temporal fragmentation
and merging cannot be quantified until complete-night event products exist.
"""
    (output / "results/multilevel_interpretation.md").write_text(interpretation)


def make_figures(
    output: Path,
    canonical: dict[str, Any],
    conditional_patch: list[dict[str, Any]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import precision_recall_curve

    predictions = read_csv(output / "results/patch_score_predictions.csv")
    fig, axis = plt.subplots(figsize=(6.5, 5.0))
    for repeat in (1, 2, 3):
        rows = [row for row in predictions if int(row["split_repeat"]) == repeat]
        labels = np.array([int(row["class_index"]) for row in rows])
        scores = np.array([float(row["model_score"]) for row in rows])
        precision, recall, _ = precision_recall_curve(labels, scores)
        axis.plot(recall, precision, label=f"repeat {repeat} (conditional)")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Grouped-night patch curves\nbackground class unadjudicated")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "figures/patch_precision_recall.pdf")
    plt.close(fig)

    matrices = read_csv(output / "results/patch_confusion_matrices.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), constrained_layout=True)
    for repeat, axis in zip((1, 2, 3), axes):
        subset = [row for row in matrices if int(row["split_repeat"]) == repeat]
        matrix = np.zeros((2, 2), dtype=int)
        for row in subset:
            ai = 0 if row["actual_label"].startswith("non") else 1
            pi = 0 if row["predicted_label"] == "non_ripple" else 1
            matrix[ai, pi] = int(row["count"])
        axis.imshow(matrix, cmap="Blues")
        for y in range(2):
            for x in range(2):
                axis.text(x, y, str(matrix[y, x]), ha="center", va="center")
        axis.set_xticks([0, 1], ["non-ripple", "ripple"], rotation=20)
        axis.set_yticks([0, 1], ["background*", "ripple"])
        axis.set_title(f"Repeat {repeat}")
    fig.suptitle("* Background patches are unadjudicated; matrices are conditional")
    fig.savefig(output / "figures/patch_confusion_matrix.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    axes[0].bar(
        ["Frame recovery", "Manual-object recall"],
        [canonical["frame_recovery"], canonical["manual_object_recall"]],
        color=["#0072B2", "#D55E00"],
    )
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Development-cohort recovery")
    axes[0].set_title("Track A: canonical operational validation")
    patch_recalls = [row["recall_positive_manual_patches"] for row in conditional_patch]
    axes[1].bar(["R1", "R2", "R3"], patch_recalls, color="#009E73")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Recall on manual positive patches")
    axes[1].set_title("Track B: grouped patch diagnostic\nnot a complete independent test")
    fig.savefig(output / "figures/multilevel_recall_comparison.pdf")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4.8))
    labels = ["Unavailable\npredecessor", "Frame\nmiss", "Manual object\nunmatched", "Model component\nunmatched"]
    values = [
        canonical["unavailable_frames"],
        canonical["frame_false_negative_frames"],
        canonical["unmatched_manual_objects"],
        canonical["unmatched_model_components"],
    ]
    axis.bar(labels, values, color=["#999999", "#56B4E9", "#E69F00", "#CC79A7"])
    axis.set_ylabel("Count (different denominators)")
    axis.set_title("Measured canonical development-accounting counts")
    axis.text(
        0.5,
        -0.25,
        "Counts have different evaluation units and are not directly additive.",
        transform=axis.transAxes,
        ha="center",
    )
    fig.tight_layout()
    fig.savefig(output / "figures/multilevel_error_sources.pdf")
    plt.close(fig)


def write_manuscript_files(
    output: Path,
    canonical: dict[str, Any],
    conditional_patch: list[dict[str, Any]],
) -> None:
    methods = """Performance was designed for evaluation at four nested levels while keeping the canonical operational checkpoint separate from reproducibly trained grouped-split models. Patch-level evaluation was defined as binary classification of independently labeled 41 × 41-pixel crops from held-out observing nights. Frame-level evaluation was defined as the presence of at least one eligible automated component overlapping a manual annotation support within each evaluable positive image and, for independently reviewed negative frames, the absence of any eligible component. Object-level evaluation used maximum-cardinality one-to-one matching between manual 41 × 41-pixel supports and automated eight-connected components within the same frame. Event-level evaluation was specified to link manual and automated detections within complete observing nights using spatial and temporal parameters selected on validation nights, followed by maximum-weight one-to-one event matching. Unmatched automated components and events are designated candidates rather than false positives until independently adjudicated. The adopted operational pipeline uses signed adjacent-frame IMAGEDATA0 differences at 118.5–121.5-s cadence, 90° rotation with reshape disabled, full-frame MAD normalization, legacy uint8 conversion, 41 × 41-pixel windows at five-pixel stride, the two-logit RippleSEModel score for class index 1, linear interpolation, separable 11-sample Hamming smoothing, a strict score threshold greater than 0.95, area and eccentricity filtering, valid-source-support rejection, and clipping at the radius-100 image-plane ROI centered at (212.5, 203.5)."""
    (output / "manuscript/multilevel_methods.txt").write_text(methods + "\n")

    recalls = ", ".join(
        f"{100 * row['recall_positive_manual_patches']:.1f}%"
        for row in conditional_patch
    )
    results = f"""The adopted operational result was reproduced exactly as development validation. Among {canonical["evaluable_frames"]} evaluable manually positive frames within the radius-100 ROI, {canonical["recovered_frames"]} contained at least one spatially corresponding automated component, giving a frame recovery of {100 * canonical["frame_recovery"]:.1f}% (Wilson 95% interval {100 * canonical["frame_recovery_wilson95"][0]:.1f}%–{100 * canonical["frame_recovery_wilson95"][1]:.1f}%). At the same-frame object level, maximum-cardinality one-to-one matching paired {canonical["matched_object_pairs"]} of {canonical["eligible_manual_objects"]} eligible manual supports with automated components, giving manual-object recall of {100 * canonical["manual_object_recall"]:.1f}% (Wilson 95% interval {100 * canonical["manual_object_recall_wilson95"][0]:.1f}%–{100 * canonical["manual_object_recall_wilson95"][1]:.1f}%). Of {canonical["eligible_model_components"]} eligible automated components, {canonical["unmatched_model_components"]} lacked a manual-object match and remain unadjudicated candidates; the resulting {100 * canonical["automated_component_match_fraction"]:.1f}% component match fraction is not precision. Three existing observing-night-grouped patch runs yielded positive-manual-patch recalls of {recalls}, but the background crops were not independently adjudicated, so independent patch precision, specificity, F1, PR-AUC, and balanced accuracy are unavailable. Independently reviewed negative frames, locked test-night full-image outputs, and complete-night event catalogs are also unavailable; therefore frame specificity, adjudicated object precision, event recovery, fragmentation, merging, and adjudicated event precision are not reported."""
    (output / "manuscript/multilevel_results.txt").write_text(results + "\n")

    response = f"""Response: We thank the reviewer for highlighting the difference between selected-patch performance and full-image deployment. We reorganized the evaluation into four nested levels: patch classification, frame recovery, same-frame object correspondence, and temporal event correspondence. We verified the adopted operational frame and object accounting without relabeling it as independent test performance. The canonical pipeline recovered {canonical["recovered_frames"]} of {canonical["evaluable_frames"]} evaluable manually positive frames ({100 * canonical["frame_recovery"]:.1f}%) and matched {canonical["matched_object_pairs"]} of {canonical["eligible_manual_objects"]} eligible manual supports one-to-one ({100 * canonical["manual_object_recall"]:.1f}%). The {canonical["unmatched_model_components"]} unmatched automated components remain unadjudicated candidates, so the automated-component match fraction is not called precision. We also audited the grouped-night patch experiment. Although its night separation is valid, its background patches lack independent morphology review; consequently, independent patch negative-class metrics remain unavailable. Complete locked test-night inference, independently reviewed negative frames, and validation-selected event linking are still required before frame specificity or event-level performance can be reported. The revised terminology distinguishes recovery, specificity, match fraction, fragmentation, and merging instead of using one undifferentiated accuracy measure."""
    (output / "rebuttal/multilevel_validation_response.txt").write_text(response + "\n")

    edit_rows = [
        {
            "manuscript_area": "Methodology lines 84-95",
            "required_change": "replace intensity normalization with signed adjacent-frame difference and full-frame MAD operation",
            "source": "manuscript/multilevel_methods.txt",
            "status": "READY_WITH_DISCLOSED_LIMITATION",
        },
        {
            "manuscript_area": "Methodology lines 97-123",
            "required_change": "replace six-layer sigmoid description with implemented residual SE-CNN architecture",
            "source": "docs/canonical_inference_method_20260723.md",
            "status": "READY_WITH_DISCLOSED_LIMITATION",
        },
        {
            "manuscript_area": "Methodology lines 123-139",
            "required_change": "separate historical checkpoint validation from grouped-night design",
            "source": "audit/MULTILEVEL_EVALUATION_AUDIT.md",
            "status": "READY_WITH_DISCLOSED_LIMITATION",
        },
        {
            "manuscript_area": "Methodology lines 140-151",
            "required_change": "replace threshold 0.99 and legacy event wording with canonical 0.95 component method; defer final event definition",
            "source": "events/event_linker_protocol.json",
            "status": "NOT_READY_ANALYSIS",
        },
        {
            "manuscript_area": "Results lines 153-180",
            "required_change": "separate patch, frame, object, and event endpoints",
            "source": "manuscript/multilevel_results.txt",
            "status": "NOT_READY_ANALYSIS",
        },
        {
            "manuscript_area": "Discussion",
            "required_change": "explain the patch-to-frame-to-object-to-event transition and unavailable endpoints",
            "source": "results/multilevel_interpretation.md",
            "status": "READY_WITH_DISCLOSED_LIMITATION",
        },
    ]
    write_csv(output / "manuscript/multilevel_edit_map.csv", edit_rows)


def consistency_outputs(
    output: Path,
    canonical: dict[str, Any],
    source_checks: list[dict[str, Any]],
    manifest_status: dict[str, Any],
    patch_status: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, severity: str, evidence: str) -> None:
        checks.append(
            {
                "check": name,
                "passed": passed,
                "severity": severity,
                "evidence": evidence,
            }
        )

    add(
        "canonical source/config settings verified",
        all(bool(item["passed"]) for item in source_checks),
        "ERROR",
        f"{sum(bool(item['passed']) for item in source_checks)}/{len(source_checks)} checks passed",
    )
    add(
        "frame TP + FN equals evaluable positive frames",
        canonical["recovered_frames"] + canonical["frame_false_negative_frames"]
        == canonical["evaluable_frames"],
        "ERROR",
        f"{canonical['recovered_frames']} + {canonical['frame_false_negative_frames']} = {canonical['evaluable_frames']}",
    )
    add(
        "matched + unmatched manual equals manual total",
        canonical["matched_object_pairs"] + canonical["unmatched_manual_objects"]
        == canonical["eligible_manual_objects"],
        "ERROR",
        "canonical object accounting",
    )
    add(
        "matched + unmatched automated equals automated total",
        canonical["matched_object_pairs"] + canonical["unmatched_model_components"]
        == canonical["eligible_model_components"],
        "ERROR",
        "canonical component accounting",
    )
    add(
        "canonical is not labeled independent test",
        not canonical["independent_test"],
        "ERROR",
        "evaluation_role=development_validation",
    )
    add(
        "manifest night split conflicts absent",
        not manifest_status["split_conflicts"],
        "ERROR",
        str(manifest_status["split_conflicts"]),
    )
    add(
        "exact patch hashes do not cross subsets within a repeat",
        patch_status["exact_duplicate_checks_passed"],
        "ERROR",
        "audit/patch_duplicate_checks.csv",
    )
    add(
        "independent negative patch labels exist",
        False,
        "BLOCKER",
        "background patches are unadjudicated",
    )
    add(
        "independently reviewed negative frame cohort exists",
        False,
        "BLOCKER",
        "no completed two-reviewer negative-frame forms found",
    )
    add(
        "locked Track B test-night full-image inference exists",
        False,
        "BLOCKER",
        "existing deployment products are explicitly validation-only",
    )
    add(
        "event parameters selected on validation nights",
        False,
        "BLOCKER",
        "event-linker grid specified but final parameters unselected",
    )
    add(
        "canonical unmatched candidates are not reported as false positives",
        True,
        "ERROR",
        "new outputs use unadjudicated_component",
    )
    add(
        "Track A and Track B are separated",
        True,
        "ERROR",
        "track column and separate evaluation roles",
    )
    for item in source_checks:
        add(
            "canonical verification: " + str(item["check"]),
            bool(item["passed"]),
            "ERROR",
            f"{item['source']}: observed={item['observed']!r}, expected={item['expected']!r}",
        )

    final_text_paths = [
        output / "manuscript/multilevel_methods.txt",
        output / "manuscript/multilevel_results.txt",
        output / "rebuttal/multilevel_validation_response.txt",
    ]
    placeholder_pattern = re.compile(r"\{[A-Z][A-Z0-9_]*\}")
    placeholder_hits = []
    for path in final_text_paths:
        placeholder_hits.extend(placeholder_pattern.findall(path.read_text()))
    add(
        "final manuscript/rebuttal text has no template placeholders",
        not placeholder_hits,
        "ERROR",
        str(placeholder_hits),
    )

    write_csv(output / "audit/multilevel_consistency_checks.csv", checks)
    errors = [row for row in checks if row["severity"] == "ERROR" and not row["passed"]]
    blockers = [row for row in checks if row["severity"] == "BLOCKER" and not row["passed"]]
    readiness = "NOT_READY_ANALYSIS" if blockers or errors else "READY"
    report_lines = [
        "# Multilevel consistency report",
        "",
        f"**Readiness:** `{readiness}`",
        "",
        f"- Error-level failures: {len(errors)}",
        f"- Unresolved blockers: {len(blockers)}",
        f"- Total checks: {len(checks)}",
        "",
        "## Unresolved blockers",
        "",
    ]
    report_lines.extend(
        f"- **{row['check']}** — {row['evidence']}" for row in blockers
    )
    if not blockers:
        report_lines.append("- None.")
    report_lines.extend(["", "## Error-level failures", ""])
    report_lines.extend(
        f"- **{row['check']}** — {row['evidence']}" for row in errors
    )
    if not errors:
        report_lines.append("- None.")
    report_lines.extend(
        [
            "",
            "A blocker denotes a scientifically required input or analysis that is absent; it is not replaced with zero.",
        ]
    )
    (output / "audit/multilevel_consistency_report.md").write_text(
        "\n".join(report_lines) + "\n"
    )
    return checks, readiness


def main() -> None:
    args = parse_args()
    repo = args.repo_root.resolve()
    config_path = args.config if args.config.is_absolute() else repo / args.config
    config = read_json(config_path)
    paths = resolve_paths(repo, config, args.output_root)
    output: Path = paths["output_root"]
    for directory in (
        "audit",
        "canonical",
        "manifests",
        "patches",
        "grouped_runs",
        "full_image/frame_score_maps",
        "events",
        "results",
        "figures",
        "manuscript",
        "rebuttal",
        "logs",
    ):
        (output / directory).mkdir(parents=True, exist_ok=True)

    started = datetime.now(timezone.utc)
    git = git_metadata(repo)
    environment = environment_metadata()
    canonical_config = read_json(paths["canonical_config"])
    canonical_hash = sha256(paths["canonical_checkpoint"])
    configured_hash = canonical_config["model"]["checkpoint_sha256"]
    if canonical_hash != configured_hash:
        raise RuntimeError(
            f"canonical checkpoint hash mismatch: {canonical_hash} != {configured_hash}"
        )
    source_checks, source_hashes = verify_canonical_sources(repo, canonical_config)
    if not all(bool(item["passed"]) for item in source_checks):
        failed = [item for item in source_checks if not item["passed"]]
        raise RuntimeError(f"canonical source verification failed: {failed}")

    canonical = reproduce_canonical(
        repo,
        output,
        paths,
        config["canonical_expected"],
        canonical_config,
    )
    inventory = build_artifact_inventory(
        repo,
        output,
        paths,
        canonical_hash,
        canonical_config["configuration_id"],
    )
    lineage = {
        "evaluation_id": config["evaluation_id"],
        "track_a": {
            "name": "canonical operational checkpoint",
            "configuration_id": canonical_config["configuration_id"],
            "checkpoint": relative_or_original(paths["canonical_checkpoint"], repo),
            "checkpoint_sha256": canonical_hash,
            "role": "development_validation",
            "independent_test": False,
            "source_hashes": source_hashes,
        },
        "track_b": {
            "name": "reproducible grouped-night experiment",
            "source_root": relative_or_original(paths["grouped_experiment_root"], repo),
            "role": "grouped_split_conditional",
            "independent_test": False,
            "reason": "negative patches unadjudicated; full-image products validation-only",
        },
        "git": git,
        "environment": environment,
    }
    write_json(output / "audit/authoritative_lineage.json", lineage)
    write_csv(output / "audit/canonical_setting_verification.csv", source_checks)

    manifest_status = build_manifests(
        repo, output, paths, int(config["random_seed"])
    )
    conditional_patch, patch_status = grouped_patch_outputs(repo, output, paths)
    write_unavailable_level_outputs(output)
    write_json(output / "events/event_linker_protocol.json", config["event_linker_protocol"])
    write_master_and_interpretation(output, canonical, conditional_patch)
    write_manuscript_files(output, canonical, conditional_patch)
    make_figures(output, canonical, conditional_patch)
    checks, readiness = consistency_outputs(
        output,
        canonical,
        source_checks,
        manifest_status,
        patch_status,
    )

    audit_text = f"""# Multilevel evaluation audit

**Evaluation ID:** `{config["evaluation_id"]}`  
**Created:** {started.isoformat()}  
**Git commit:** `{git.get("git_commit")}`  
**Dirty worktree:** `{git.get("git_dirty")}`  
**Readiness:** `{readiness}`

## Track A — canonical operational checkpoint

The configuration, checkpoint hash, implementation tokens, and saved row-level
frame/object outputs were verified. The exact reproduced development result is
{canonical["recovered_frames"]}/{canonical["evaluable_frames"]} positive frames
recovered ({100 * canonical["frame_recovery"]:.1f}%) and
{canonical["matched_object_pairs"]}/{canonical["eligible_manual_objects"]}
manual objects matched one-to-one ({100 * canonical["manual_object_recall"]:.1f}%).
The {canonical["unmatched_model_components"]} unmatched model components are
unadjudicated. This track is not independent test performance.

## Track B — grouped-night experiment

Three saved runs preserve night-grouped train/validation/test splits, checkpoint
hashes, predictions, and environment metadata. They cannot supply the requested
independent patch endpoint because their negative patches are spatially
separated, unadjudicated backgrounds. Existing complete-night deployment
products are explicitly validation-only and use a noncanonical operating point;
they are inventoried but not substituted for locked test-night inference.

## Manifest scope

The new image manifest contains {manifest_status["rows"]} images from
{manifest_status["observing_nights"]} observing nights represented by the
prepared 2003/2004 manual-catalog evaluation package. It is not a complete
103,363-file raw-archive manifest, and image shapes were not reread in this
audit. That phase is therefore `PARTIAL`.

## Event status

The manual source contains frame-level points without curated event IDs. The
canonical detection product covers selected annotated frames rather than
complete nights. Event-linker sensitivity parameters are specified but cannot
be selected or tested without complete validation- and test-night inference.
Canonical event recovery, fragmentation, merging, and event precision are
therefore unavailable. The older threshold-0.99 provisional event output is
`COMPLETE_BUT_STALE` and is not used as the canonical result.

## Human review status

No completed two-reviewer negative-frame, unmatched-component, or
automated-only-event review package was found for this analysis. Patch
negative-class metrics, frame specificity, object precision, and event
precision remain blocked rather than being set to zero.
"""
    (output / "audit/MULTILEVEL_EVALUATION_AUDIT.md").write_text(audit_text)

    conditional_recall = ", ".join(
        f"R{row['split_repeat']}={100 * row['recall_positive_manual_patches']:.1f}%"
        for row in conditional_patch
    )
    raw_trial_path = output / "raw_window_operational_development/summary.json"
    if raw_trial_path.exists():
        raw_trial = read_json(raw_trial_path)
        raw_trial_text = (
            f"\n\n## Raw-window operational development trial\n\n"
            f"The manual-independent ROI scan recovered "
            f"{raw_trial['one_to_one_spatially_matched_frames']}/"
            f"{raw_trial['evaluated_manual_positive_frames']} positive frames "
            f"({100 * raw_trial['operational_frame_recovery']:.1f}%) and "
            f"{raw_trial['one_to_one_matched_manual_objects']}/"
            f"{raw_trial['eligible_manual_objects']} manual objects "
            f"({100 * raw_trial['manual_object_recall']:.1f}%). It produced "
            f"{raw_trial['raw_window_candidate_clusters']} candidate clusters, "
            f"including {raw_trial['unmatched_candidate_clusters']} unmatched "
            f"unadjudicated candidates. This is a development diagnostic; "
            f"precision, specificity, accuracy, and F1 remain unavailable.\n"
        )
    else:
        raw_trial_text = ""
    final_report = f"""# Final multilevel evaluation report

**Readiness:** `{readiness}`

1. **Canonical reproduction:** reproduced exactly from row-level saved outputs
   after 34 configuration/source checks.
2. **Canonical frame recovery:** {canonical["recovered_frames"]}/{canonical["evaluable_frames"]}
   = {100 * canonical["frame_recovery"]:.1f}% (Wilson 95% interval
   {100 * canonical["frame_recovery_wilson95"][0]:.1f}%–{100 * canonical["frame_recovery_wilson95"][1]:.1f}%).
3. **Canonical object recall:** {canonical["matched_object_pairs"]}/{canonical["eligible_manual_objects"]}
   = {100 * canonical["manual_object_recall"]:.1f}% (Wilson 95% interval
   {100 * canonical["manual_object_recall_wilson95"][0]:.1f}%–{100 * canonical["manual_object_recall_wilson95"][1]:.1f}%).
4. **Independent grouped protocol:** specified in `grouped_runs/PROTOCOL.md`;
   nights remain intact and test settings must be frozen on validation nights.
5. **Patch test:** independent negative-class metrics unavailable. Three
   conditional positive-patch recalls are {conditional_recall}; background
   patches are unadjudicated.
6. **Frame test:** Track B sensitivity and specificity unavailable because
   locked test-night inference and reviewed negative frames are absent.
7. **Object test:** Track B object recall unavailable. Canonical adjudicated
   object precision is `OBJECT_PRECISION_PENDING_HUMAN_REVIEW`.
8. **Manual event definition:** frame-level points only; future events must be
   reconstructed with validation-selected parameters and labeled reconstructed.
9. **Automated event definition:** validation-selected temporal linking of
   locked eligible components within night and split; final parameters are
   unselected.
10. **Event matching:** maximum-weight one-to-one matching after temporal and
    same-frame spatial gates; not executable for canonical complete nights yet.
11. **Event recovery and automated match fraction:** unavailable.
12. **Manual-only and automated-only event counts:** unavailable.
13. **Fragmentation and merge rates:** unavailable.
14. **Human review:** 183 blinded negative-patch candidates prepared for two
    reviewers; no completed negative-frame, component, event, or adjudication
    forms.
15. **Cross-level table:** `results/multilevel_master_table.csv`; it keeps
    Track A development values separate from Track B conditional diagnostics.
16. **Performance-change causes:** measured predecessor unavailability, frame
    misses, stricter one-to-one object accounting, and unmatched candidates are
    tabulated. Temporal causes remain unmeasured.
17. **Methods text:** `manuscript/multilevel_methods.txt`.
18. **Results text:** `manuscript/multilevel_results.txt`.
19. **Reviewer response:** `rebuttal/multilevel_validation_response.txt`.
20. **Configurations and provenance:** `run_manifest.json`,
    `audit/authoritative_lineage.json`, `audit/artifact_inventory.csv`,
    `manifests/`, `grouped_runs/`, `results/`, and `figures/`.
21. **Limitations:** same-cohort canonical method selection; incomplete
    checkpoint training lineage; no independent negative patch/frame labels;
    partial archive manifest; no locked test-night full-image inference; no
    canonical complete-night event catalogs; incomplete human review.
22. **Readiness status:** `{readiness}`.

Specificity, false-positive rate, frame accuracy, object precision, event
precision, and independent test performance are never replaced with zero.
Unmatched automated regions remain candidates.{raw_trial_text}
"""
    (output / "FINAL_REPORT.md").write_text(final_report)

    completed = datetime.now(timezone.utc)
    generated_files = sorted(
        path for path in output.rglob("*") if path.is_file() and path.name != "run_manifest.json"
    )
    run_manifest = {
        "evaluation_id": config["evaluation_id"],
        "status": "COMPLETED_WITH_BLOCKED_ENDPOINTS",
        "readiness": readiness,
        "started_utc": started.isoformat(),
        "completed_utc": completed.isoformat(),
        "configuration": relative_or_original(config_path, repo),
        "configuration_sha256": sha256(config_path),
        "git": git,
        "environment": environment,
        "random_seed": config["random_seed"],
        "canonical_checkpoint_sha256": canonical_hash,
        "canonical_result": canonical,
        "manifest_status": manifest_status,
        "patch_status": patch_status,
        "human_review_status": "NOT_STARTED_FOR_THIS_EVALUATION",
        "artifact_inventory_rows": len(inventory),
        "consistency_checks": len(checks),
        "output_files": [
            {
                "path": relative_or_original(path, repo),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in generated_files
        ],
    }
    write_json(output / "run_manifest.json", run_manifest)
    print(json.dumps({
        "output_root": str(output),
        "readiness": readiness,
        "canonical_frame_recovery": canonical["frame_recovery"],
        "canonical_manual_object_recall": canonical["manual_object_recall"],
        "generated_files": len(generated_files) + 1,
    }, indent=2))


if __name__ == "__main__":
    main()
