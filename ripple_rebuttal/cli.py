"""Command-line control plane for reproducible rebuttal experiments."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

from .audit import SUMMARY_COLUMNS, exposure_summary, ingest_audit_labels, summary_row
from .events import associate_temporally, event_catalog, event_metrics, match_catalogs
from .metrics import brier_score, reliability, select_operating_point
from .splits import repeated_group_splits, validate_splits
from .utils import (
    RebuttalError, completed, environment_paths, load_config, read_csv,
    repo_root, run_directory, status_record, write_csv, write_json,
)

OUTPUT_DIRS = (
    "manifests", "checkpoints", "logs", "patch_metrics", "full_image_predictions",
    "event_catalogs", "matching", "audit_montages", "calibration",
    "postprocess_sweeps", "exposure", "figures", "tables", "runs",
)


class _ResumeComplete(Exception):
    """Internal control flow for an already completed hash-identical stage."""


def _output_root(args: argparse.Namespace) -> Path:
    value = args.output_root or os.environ.get("OUTPUT_ROOT") or "outputs"
    path = Path(value)
    if not path.is_absolute():
        path = repo_root() / path
    return path.resolve()


def _init_output(root: Path) -> None:
    for name in OUTPUT_DIRS:
        (root / name).mkdir(parents=True, exist_ok=True)


def _config(args: argparse.Namespace) -> dict[str, Any]:
    return load_config(args.config) if getattr(args, "config", None) else {"command": args.command}


def _prepare(args: argparse.Namespace, stage: str) -> tuple[dict[str, Any], Path, Path]:
    config, output = _config(args), _output_root(args)
    _init_output(output)
    run_dir = run_directory(output, stage, config)
    if getattr(args, "resume", False) and completed(run_dir):
        print(f"SKIPPED_RESUME: {run_dir}")
        raise _ResumeComplete
    return config, output, run_dir


def _not_run(run_dir: Path, stage: str, config: Mapping[str, Any], reason: str) -> int:
    status_record(run_dir, stage, "NOT_RUN", reason=reason, config=config)
    print(f"NOT_RUN: {reason}")
    return 2


def command_audit(args: argparse.Namespace) -> int:
    config, _, run_dir = _prepare(args, "audit")
    audit = repo_root() / "docs/EXPERIMENT_AUDIT.md"
    if not audit.exists():
        return _not_run(run_dir, "audit", config, f"missing required audit document: {audit}")
    paths = environment_paths()
    inventory = {name: {"path": str(path) if path else None, "exists": bool(path and path.exists())} for name, path in paths.items()}
    write_json(run_dir / "path_inventory.json", inventory)
    status_record(run_dir, "audit", "DRY_RUN" if args.dry_run else "COMPLETED", config=config, extra={"audit_path": str(audit), "inventory": inventory})
    print(audit)
    return 0


def command_validate_data(args: argparse.Namespace) -> int:
    config, _, run_dir = _prepare(args, "validate-data")
    paths = environment_paths({"RAW_IMAGE_ROOT": args.raw_image_root, "PATCH_DATA_ROOT": args.patch_data_root,
                               "MANUAL_CATALOG_PATH": args.manual_catalog, "ANNOTATION_PATH": args.annotation_path})
    report: dict[str, Any] = {"paths": {}, "errors": []}
    for name, path in paths.items():
        if name in {"REPO_ROOT", "OUTPUT_ROOT", "AUDIT_LABEL_PATH"}:
            continue
        entry = {"path": str(path) if path else None, "exists": bool(path and path.exists()), "file_count": None}
        if path and path.is_dir():
            limit = 10_000 if args.dry_run else None
            count = 0
            capped = False
            for item in path.rglob("*"):
                if item.is_file():
                    count += 1
                    if limit is not None and count >= limit:
                        capped = True
                        break
            entry["file_count"] = count
            entry["count_is_lower_bound"] = capped
        report["paths"][name] = entry
    manifest = Path(args.manifest).resolve() if args.manifest else None
    if manifest:
        if not manifest.exists():
            report["errors"].append(f"missing manifest: {manifest}")
        else:
            rows = read_csv(manifest)
            report["manifest_rows"] = len(rows)
            required = {"source_filename", "timestamp", "class_label"}
            if rows and not required <= set(rows[0]):
                report["errors"].append(f"manifest missing columns: {sorted(required - set(rows[0]))}")
    write_json(run_dir / "data_validation.json", report)
    status = "DRY_RUN" if args.dry_run else ("FAILED" if report["errors"] else "COMPLETED")
    status_record(run_dir, "validate-data", status, reason="; ".join(report["errors"]), config=config, extra=report)
    print(run_dir / "data_validation.json")
    return 1 if report["errors"] else 0


def command_create_splits(args: argparse.Namespace) -> int:
    config, output, run_dir = _prepare(args, "create-splits")
    manifest = Path(args.manifest).resolve()
    if not manifest.exists():
        return _not_run(run_dir, "create-splits", config, f"manifest unavailable: {manifest}")
    rows = read_csv(manifest)
    split_cfg = config.get("split", config)
    if args.dry_run:
        status_record(run_dir, "create-splits", "DRY_RUN", config=config, extra={"input_rows": len(rows), "intended_repeats": split_cfg.get("repeats", 3)})
        print(f"DRY_RUN input_rows={len(rows)}")
        return 0
    split_rows = repeated_group_splits(
        rows, split_cfg["seasons"], repeats=int(split_cfg.get("repeats", 3)),
        seed=int(split_cfg.get("seed", 731)), fractions=split_cfg.get("fractions"),
        night_boundary_hour=int(split_cfg.get("night_boundary_hour", 12)),
    )
    destination = output / "manifests" / f"night_splits_{run_dir.name.split('-')[-1]}.csv"
    write_csv(destination, split_rows, list(split_rows[0]) if split_rows else [])
    summary = validate_splits(split_rows)
    write_json(destination.with_suffix(".summary.json"), summary)
    status_record(run_dir, "create-splits", "COMPLETED", config=config, extra={"manifest": str(destination), "summary": summary})
    print(destination)
    return 0


def _require_ml(stage: str, args: argparse.Namespace, config: dict[str, Any], run_dir: Path) -> int:
    paths = environment_paths({"PATCH_DATA_ROOT": getattr(args, "patch_data_root", None), "RAW_IMAGE_ROOT": getattr(args, "raw_image_root", None)})
    intended = {"stage": stage, "config": config, "paths": {key: str(value) if value else None for key, value in paths.items()}}
    if args.dry_run:
        status_record(run_dir, stage, "DRY_RUN", config=config, extra=intended)
        print(json.dumps(intended, indent=2))
        return 0
    try:
        import numpy  # noqa: F401
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError as exc:
        return _not_run(run_dir, stage, config, f"ML dependency unavailable: {exc.name}")
    return _not_run(run_dir, stage, config, "canonical night-level split manifest and source-linked patch loader are required; legacy ImageFolder data lack provenance")


def command_train(args: argparse.Namespace) -> int:
    config, _, run_dir = _prepare(args, "train")
    return _require_ml("train", args, config, run_dir)


def command_ablation(args: argparse.Namespace) -> int:
    config, _, run_dir = _prepare(args, "ablation-grid")
    intended = [
        {"normalization": normalization, "architecture": architecture, "split_repeat": repeat, "retrain_from_scratch": True}
        for normalization, architecture, repeat in itertools.product(
            ("standard", "mad"), ("vanilla", "secnn"), range(int(config.get("split", {}).get("repeats", 3)))
        )
    ]
    write_json(run_dir / "intended_runs.json", intended)
    if args.dry_run:
        status_record(run_dir, "ablation-grid", "DRY_RUN", config=config, extra={"intended_runs": intended})
        print(run_dir / "intended_runs.json")
        return 0
    return _require_ml("ablation-grid", args, config, run_dir)


def command_infer(args: argparse.Namespace) -> int:
    config, _, run_dir = _prepare(args, "full-image-inference")
    cache_key = {"checkpoint": args.checkpoint, "night": args.night, "split_manifest": args.split_manifest,
                 "split": args.split, "preprocessing": config.get("preprocessing"), "inference": config.get("inference")}
    write_json(run_dir / "cache_key.json", cache_key)
    if not args.checkpoint:
        return _not_run(run_dir, "full-image-inference", config, "checkpoint path is required")
    return _require_ml("full-image-inference", args, config, run_dir)


def _optional_float(value: Any) -> float | None:
    return None if value in (None, "", "NA", "null") else float(value)


def command_build_events(args: argparse.Namespace) -> int:
    config, output, run_dir = _prepare(args, "build-events")
    source = Path(args.detections).resolve()
    if not source.exists():
        return _not_run(run_dir, "build-events", config, f"detection catalog unavailable: {source}")
    rows = read_csv(source)
    options = config.get("event_building", config)
    if args.dry_run:
        status_record(run_dir, "build-events", "DRY_RUN", config=config, extra={"detection_count": len(rows)})
        return 0
    linked = associate_temporally(
        rows, cadence_minutes=float(options.get("cadence_minutes", 2)),
        allowed_missing_frames=int(options.get("allowed_missing_frames", 0)),
        centroid_distance_pixels=_optional_float(options.get("centroid_distance_pixels")),
        minimum_iou=_optional_float(options.get("minimum_iou")),
    )
    events = event_catalog(linked, cadence_minutes=float(options.get("cadence_minutes", 2)), inclusive_duration=bool(options.get("inclusive_duration", True)))
    linked_path = output / "event_catalogs" / "linked_detections.csv"
    event_path = output / "event_catalogs" / "events.csv"
    write_csv(linked_path, linked)
    write_csv(event_path, events)
    status_record(run_dir, "build-events", "COMPLETED", config=config, extra={"linked_detections": len(linked), "events": len(events), "event_catalog": str(event_path)})
    print(event_path)
    return 0


def command_match(args: argparse.Namespace) -> int:
    config, output, run_dir = _prepare(args, "match-catalogs")
    manual, automated = Path(args.manual).resolve(), Path(args.automated).resolve()
    missing = [str(path) for path in (manual, automated) if not path.exists()]
    if missing:
        return _not_run(run_dir, "match-catalogs", config, "missing catalogs: " + ", ".join(missing))
    manual_rows, automated_rows = read_csv(manual), read_csv(automated)
    options = config.get("matching", config)
    if args.dry_run:
        status_record(run_dir, "match-catalogs", "DRY_RUN", config=config, extra={"manual_events": len(manual_rows), "automated_events": len(automated_rows)})
        return 0
    matches = match_catalogs(
        manual_rows, automated_rows,
        maximum_temporal_gap_minutes=float(options.get("maximum_temporal_gap_minutes", 0)),
        maximum_centroid_distance=_optional_float(options.get("maximum_centroid_distance")),
        minimum_iou=_optional_float(options.get("minimum_iou")),
        minimum_overlapping_frames=int(options.get("minimum_overlapping_frames", 0)),
        cadence_minutes=float(options.get("cadence_minutes", 2)),
    )
    destination = output / "matching" / "event_matches.csv"
    write_csv(destination, matches)
    metric = event_metrics(matches, len(manual_rows), len(automated_rows))
    write_json(output / "matching" / "event_metrics.json", metric)
    status_record(run_dir, "match-catalogs", "COMPLETED", config=config, extra=metric)
    print(destination)
    return 0


def command_audit_montages(args: argparse.Namespace) -> int:
    config, _, run_dir = _prepare(args, "audit-montages")
    source = Path(args.candidates).resolve()
    if not source.exists():
        return _not_run(run_dir, "audit-montages", config, f"candidate manifest unavailable: {source}")
    count = len(read_csv(source))
    if args.dry_run:
        status_record(run_dir, "audit-montages", "DRY_RUN", config=config, extra={"candidate_count": count})
        return 0
    try:
        import matplotlib  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        return _not_run(run_dir, "audit-montages", config, f"montage dependency unavailable: {exc.name}")
    return _not_run(run_dir, "audit-montages", config, "canonical candidate source-image and score-map paths are required")


def command_ingest_audit(args: argparse.Namespace) -> int:
    config, output, run_dir = _prepare(args, "ingest-audit-labels")
    path = Path(args.labels).resolve()
    if not path.exists():
        return _not_run(run_dir, "ingest-audit-labels", config, f"audit labels unavailable: {path}")
    report = ingest_audit_labels(read_csv(path))
    destination = output / "tables" / "audit_label_summary.json"
    write_json(destination, report)
    status_record(run_dir, "ingest-audit-labels", "DRY_RUN" if args.dry_run else "COMPLETED", config=config, extra=report)
    print(destination)
    return 0


def command_calibration(args: argparse.Namespace) -> int:
    config, output, run_dir = _prepare(args, "calibration")
    path = Path(args.predictions).resolve()
    if not path.exists():
        return _not_run(run_dir, "calibration", config, f"prediction file unavailable: {path}")
    rows = read_csv(path)
    selected = [row for row in rows if row.get("split") == args.split]
    if args.split != "test":
        return _not_run(run_dir, "calibration", config, "reported calibration metrics are evaluated on test; calibrator fitting is restricted to validation")
    labels, scores = [int(row["label"]) for row in selected], [float(row["score"]) for row in selected]
    if args.dry_run:
        status_record(run_dir, "calibration", "DRY_RUN", config=config, extra={"rows": len(selected)})
        return 0
    bins, ece = reliability(labels, scores, int(config.get("calibration", {}).get("bins", 10)))
    write_csv(output / "calibration" / "reliability.csv", bins)
    report = {"sample_count": len(labels), "brier_score": brier_score(labels, scores), "expected_calibration_error": ece, "score_term": "model score"}
    write_json(output / "calibration" / "metrics.json", report)
    status_record(run_dir, "calibration", "COMPLETED", config=config, extra=report)
    return 0


def command_sweep(args: argparse.Namespace) -> int:
    config, output, run_dir = _prepare(args, "postprocess-sweep")
    sweep = config.get("sweep", config)
    combinations = [
        {"threshold": t, "spatial_merge_distance": d, "allowed_temporal_gap": g}
        for t, d, g in itertools.product(sweep.get("thresholds", []), sweep.get("spatial_merge_distances", []), sweep.get("allowed_temporal_gaps", []))
    ]
    write_csv(output / "postprocess_sweeps" / "intended_combinations.csv", combinations)
    if args.dry_run:
        status_record(run_dir, "postprocess-sweep", "DRY_RUN", config=config, extra={"combination_count": len(combinations)})
        return 0
    if not args.validation_metrics or not Path(args.validation_metrics).exists():
        return _not_run(run_dir, "postprocess-sweep", config, "cached validation score maps and event-level sweep metrics are required")
    selected = select_operating_point(read_csv(Path(args.validation_metrics)), source_split="validation", minimum_recovery=float(sweep.get("minimum_recovery", 0.9)))
    write_json(output / "postprocess_sweeps" / "locked_operating_point.json", selected)
    status_record(run_dir, "postprocess-sweep", "COMPLETED", config=config, extra={"selected": selected})
    return 0


def command_lifetimes(args: argparse.Namespace) -> int:
    config, output, run_dir = _prepare(args, "reconstruct-lifetimes")
    path = Path(args.events).resolve()
    if not path.exists():
        return _not_run(run_dir, "reconstruct-lifetimes", config, f"event catalog unavailable: {path}")
    rows = read_csv(path)
    summary = {f"events_over_{value}_minutes": sum(float(row["duration_minutes"]) > value for row in rows) for value in (30, 45, 60, 120)}
    write_csv(output / "event_catalogs" / "long_event_audit_list.csv", [row for row in rows if float(row["duration_minutes"]) > 30])
    status_record(run_dir, "reconstruct-lifetimes", "DRY_RUN" if args.dry_run else "COMPLETED", config=config, extra=summary)
    return 0


def command_exposure(args: argparse.Namespace) -> int:
    config, output, run_dir = _prepare(args, "calculate-exposure")
    path = Path(args.images).resolve()
    if not path.exists():
        return _not_run(run_dir, "calculate-exposure", config, f"image QC manifest unavailable: {path}")
    rows = exposure_summary(read_csv(path), cadence_minutes=float(config.get("exposure", config).get("cadence_minutes", 2)))
    destination = output / "exposure" / "exposure.csv"
    write_csv(destination, rows)
    status_record(run_dir, "calculate-exposure", "DRY_RUN" if args.dry_run else "COMPLETED", config=config, extra={"group_count": len(rows)})
    print(destination)
    return 0


def command_hard_negative(args: argparse.Namespace) -> int:
    config, _, run_dir = _prepare(args, "hard-negative")
    if not args.labels or not Path(args.labels).exists():
        return _not_run(run_dir, "hard-negative", config, "adjudicated audit labels are required")
    return _require_ml("hard-negative", args, config, run_dir)


def command_final(args: argparse.Namespace) -> int:
    config, output, run_dir = _prepare(args, "final-catalog")
    lock = output / "postprocess_sweeps" / "locked_operating_point.json"
    heldout = output / "tables" / "heldout_summary.csv"
    if not lock.exists() or not heldout.exists():
        return _not_run(run_dir, "final-catalog", config, "locked validation operating point and immutable held-out summary are required before final training")
    return _require_ml("final-catalog", args, config, run_dir)


def command_summarize(args: argparse.Namespace) -> int:
    config, output, run_dir = _prepare(args, "summarize")
    rows = []
    for path in sorted((output / "runs").glob("*/status.json")):
        record = json.loads(path.read_text())
        values = {"status": record.get("status"), "config_path": record.get("config", {}).get("_config_path", "NA")}
        values.update(record.get("summary", {}))
        rows.append(summary_row(values))
    if not rows:
        rows = [summary_row({"status": "NOT_RUN"})]
    destination = output / "tables" / "minimum_summary.csv"
    write_csv(destination, rows, SUMMARY_COLUMNS)
    selected = ["split_repeat", "normalization", "architecture", "patch_f1", "manual_catalog_recovery", "automated_only_per_100_hours", "status"]
    lines = ["\\begin{tabular}{" + "l" * len(selected) + "}", " & ".join(name.replace("_", "\\_") for name in selected) + " \\\\", "\\hline"]
    for row in rows:
        lines.append(" & ".join(str(row[name]).replace("_", "\\_") for name in selected) + " \\\\")
    lines.append("\\end{tabular}")
    (output / "tables" / "minimum_summary.tex").write_text("\n".join(lines) + "\n")
    status_record(run_dir, "summarize", "DRY_RUN" if args.dry_run else "COMPLETED", config=config, extra={"rows": len(rows)})
    print(destination)
    return 0


def command_orchestrate(args: argparse.Namespace) -> int:
    config, _, run_dir = _prepare(args, "orchestrate")
    stages = ["audit", "validate-data", "create-splits", "ablation-grid", "full-image-inference", "build-events", "match-catalogs", "audit-montages", "ingest-audit-labels", "hard-negative", "calibration", "postprocess-sweep", "reconstruct-lifetimes", "calculate-exposure", "final-catalog", "summarize"]
    write_json(run_dir / "sequence.json", {"stages": stages, "resume": True, "dry_run": args.dry_run})
    status_record(run_dir, "orchestrate", "DRY_RUN" if args.dry_run else "NOT_RUN", reason="" if args.dry_run else "canonical source-linked patch manifest is required", config=config, extra={"stages": stages})
    print(run_dir / "sequence.json")
    return 0 if args.dry_run else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rrp-rebuttal", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    def add(name: str, function: Callable[[argparse.Namespace], int]) -> argparse.ArgumentParser:
        item = sub.add_parser(name)
        item.add_argument("--config")
        item.add_argument("--output-root")
        item.add_argument("--dry-run", action="store_true")
        item.add_argument("--resume", action="store_true")
        item.set_defaults(function=function)
        return item
    add("audit", command_audit)
    p = add("validate-data", command_validate_data); p.add_argument("--raw-image-root"); p.add_argument("--patch-data-root"); p.add_argument("--manual-catalog"); p.add_argument("--annotation-path"); p.add_argument("--manifest")
    p = add("create-splits", command_create_splits); p.add_argument("--manifest", required=True)
    p = add("train", command_train); p.add_argument("--patch-data-root")
    p = add("ablation-grid", command_ablation); p.add_argument("--patch-data-root")
    p = add("infer", command_infer); p.add_argument("--checkpoint"); p.add_argument("--night"); p.add_argument("--split-manifest"); p.add_argument("--split", choices=("train", "validation", "test", "full_archive")); p.add_argument("--raw-image-root")
    p = add("build-events", command_build_events); p.add_argument("--detections", required=True)
    p = add("match-catalogs", command_match); p.add_argument("--manual", required=True); p.add_argument("--automated", required=True)
    p = add("audit-montages", command_audit_montages); p.add_argument("--candidates", required=True)
    p = add("ingest-audit-labels", command_ingest_audit); p.add_argument("--labels", required=True)
    p = add("calibration", command_calibration); p.add_argument("--predictions", required=True); p.add_argument("--split", default="test")
    p = add("train-hard-negative", command_hard_negative); p.add_argument("--labels"); p.add_argument("--patch-data-root")
    p = add("sweep-postprocess", command_sweep); p.add_argument("--validation-metrics")
    p = add("reconstruct-lifetimes", command_lifetimes); p.add_argument("--events", required=True)
    p = add("calculate-exposure", command_exposure); p.add_argument("--images", required=True)
    p = add("final-catalog", command_final); p.add_argument("--patch-data-root"); p.add_argument("--raw-image-root")
    add("summarize", command_summarize)
    add("orchestrate", command_orchestrate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.function(args))
    except _ResumeComplete:
        return 0
    except RebuttalError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
