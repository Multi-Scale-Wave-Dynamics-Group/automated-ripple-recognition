from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from . import CANONICAL_ID, DEFAULT_SEED, EXPECTED_CHECKPOINT_SHA256
from .core import group_candidates, reproduce
from .checks import consistency_checks, write_report
from .io import initialize, provenance, read_csv, resolve, sha256, write_csv, write_json
from .manuscript import write_interim
from .review import adjudicate, ingest, make_forms
from .selection import make_atlas, make_supplement, render_figure3, select_figure3
from .visuals import build_sequences, coordinate_diagnostic, make_bookkeeping

DEFAULT_CONFIG = "configs/canonical_inference_r100clip_threshold095.json"
DEFAULT_CHECKPOINT = "previous_weight/best_model_RippleSEModel.pth"
DEFAULT_DETECTIONS = "outputs/manual_location_validation_20260722/model_095_r100clip_timediff_detections.csv"
DEFAULT_MANUAL = "outputs/manual_location_validation_20260722/manual_location_overlay_manifest.csv"
DEFAULT_FRAMES = "outputs/manual_location_validation_20260722/model_095_r100clip_timediff_overlay_manifest.csv"
DEFAULT_IMAGE_MANIFEST = "outputs/manual_validation/prepared/image_manifest.csv"
DEFAULT_RAW_ROOT = "Nakamura_imager"
DEFAULT_SCORE_ROOT = "outputs/manual_location_validation_20260722/score_cache_model_timediff/91dc7686690c1e2c"
DEFAULT_SOURCE_VALIDATION = "outputs/manual_location_validation_20260722/radius100_threshold095_r100clip_object_validation"
DEFAULT_OUTPUT = "outputs/reviewer1_unmatched_component_audit_20260729_v1"


def paths(args) -> dict[str, Path]:
    repo = Path(os.environ.get("REPO_ROOT") or Path.cwd()).resolve()
    return {
        "repo": repo,
        "config": resolve(repo, args.config, "CANONICAL_CONFIG", DEFAULT_CONFIG),
        "checkpoint": resolve(repo, args.checkpoint, "CANONICAL_CHECKPOINT", DEFAULT_CHECKPOINT),
        "detections": resolve(repo, args.component_catalog, "CANONICAL_COMPONENT_CATALOG", DEFAULT_DETECTIONS),
        "manual": resolve(repo, args.manual_catalog, "MANUAL_CATALOG_PATH", DEFAULT_MANUAL),
        "frames": resolve(repo, args.frame_manifest, "CANONICAL_FRAME_MANIFEST", DEFAULT_FRAMES),
        "images": resolve(repo, args.image_manifest, "RAW_IMAGE_MANIFEST", DEFAULT_IMAGE_MANIFEST),
        "raw_root": resolve(repo, args.raw_image_root, "RAW_IMAGE_ROOT", DEFAULT_RAW_ROOT),
        "score_root": resolve(repo, args.score_map_root, "SCORE_MAP_ROOT", DEFAULT_SCORE_ROOT),
        "source_validation": resolve(repo, args.source_validation, "CANONICAL_VALIDATION_ROOT", DEFAULT_SOURCE_VALIDATION),
        "output": resolve(repo, args.output_root, "OUTPUT_ROOT", DEFAULT_OUTPUT),
    }


def verify_inputs(p: dict[str, Path]) -> dict[str, Any]:
    missing = [name for name, path in p.items() if name not in ("repo", "output") and not path.exists()]
    if missing:
        raise FileNotFoundError("missing inputs: " + ", ".join(f"{name}={p[name]}" for name in missing))
    config = json.loads(p["config"].read_text())
    checks = {
        "configuration_id": config.get("configuration_id") == CANONICAL_ID,
        "strict_threshold": config.get("score_processing", {}).get("decision_rule") == "interpolated_smoothed_score > 0.95",
        "checkpoint_hash": sha256(p["checkpoint"]) == EXPECTED_CHECKPOINT_SHA256,
        "checkpoint_hash_matches_config": sha256(p["checkpoint"]) == config.get("model", {}).get("checkpoint_sha256"),
        "patch_size_41": config.get("model", {}).get("patch_size_pixels") == 41,
        "stride_5": config.get("model", {}).get("stride_pixels") == 5,
        "roi_radius_100": config.get("roi", {}).get("radius_pixels") == 100,
        "roi_center": (config.get("roi", {}).get("center_x"), config.get("roi", {}).get("center_y")) == (212.5, 203.5),
    }
    if not all(checks.values()):
        raise RuntimeError("canonical input verification failed: " + json.dumps(checks, sort_keys=True))
    return checks


def inventory_rows(p: dict[str, Path]) -> list[dict[str, Any]]:
    source_summary = p["source_validation"] / "summary.json"
    summary = json.loads(source_summary.read_text()) if source_summary.is_file() else {}
    artifacts = [
        ("canonical configuration", p["config"], "COMPLETE_VALID"),
        ("canonical checkpoint", p["checkpoint"], "COMPLETE_VALID"),
        ("canonical component catalog", p["detections"], "COMPLETE_VALID"),
        ("manual-object source catalog", p["manual"], "COMPLETE_VALID"),
        ("canonical frame manifest", p["frames"], "COMPLETE_VALID"),
        ("same-frame object summary", source_summary, "COMPLETE_VALID" if source_summary.is_file() else "MISSING"),
        ("same-frame match table", p["source_validation"] / "one_to_one_true_positive_pairs.csv",
         "COMPLETE_VALID" if (p["source_validation"] / "one_to_one_true_positive_pairs.csv").is_file() else "MISSING"),
        ("existing unmatched form", p["source_validation"] / "unmatched_model_candidate_review_form.csv",
         "COMPLETE_BUT_STALE" if (p["source_validation"] / "unmatched_model_candidate_review_form.csv").is_file() else "MISSING"),
        ("cached score maps", p["detections"].parent / "score_cache_model_timediff",
         "COMPLETE_VALID" if (p["detections"].parent / "score_cache_model_timediff").is_dir() else "MISSING"),
        ("previous Figure 3", p["repo"] / "revision_outputs/figures/fig3_detection_example_revised.pdf",
         "COMPLETE_BUT_STALE" if (p["repo"] / "revision_outputs/figures/fig3_detection_example_revised.pdf").is_file() else "MISSING"),
        ("prior event review packages", p["repo"] / "outputs/frame_event_audit_20260721_v1/review",
         "COMPLETE_BUT_STALE" if (p["repo"] / "outputs/frame_event_audit_20260721_v1/review").is_dir() else "MISSING"),
    ]
    rows = []
    config = json.loads(p["config"].read_text())
    for kind, path, status in artifacts:
        rows.append({
            "artifact": kind, "path": str(path.resolve()), "run_id": path.parent.name,
            "configuration_id": config["configuration_id"],
            "checkpoint_hash": EXPECTED_CHECKPOINT_SHA256,
            "input_catalog_hash": sha256(path) if path.is_file() else "",
            "coordinate_convention": "zero-based image[y,x], x column, y row, upper-left origin",
            "operational_threshold": ">0.95",
            "number_model_components": summary.get("eligible_model_objects", ""),
            "number_matches": summary.get("one_to_one_true_positive_pairs", ""),
            "number_unmatched_components": summary.get("unadjudicated_model_fp_candidates", ""),
            "status": status,
            "reason": ("authoritative canonical artifact" if status == "COMPLETE_VALID"
                       else "different unit/configuration or missing fields required by this component audit"
                       if status == "COMPLETE_BUT_STALE" else "artifact not found"),
        })
    return rows


def command_inventory(args) -> int:
    p = paths(args)
    checks = verify_inputs(p)
    rows = inventory_rows(p)
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN", "canonical_checks": checks, "artifacts": rows}, indent=2))
        return 0
    initialize(p["output"])
    write_csv(p["output"] / "audit/existing_artifacts.csv", rows)
    prov = provenance(p["repo"], p["config"], p["checkpoint"], p["detections"], p["manual"], args.seed)
    prov["canonical_checks"] = checks
    write_json(p["output"] / "audit/provenance.json", prov)
    text = f"""# Unmatched-component audit

Configuration `{CANONICAL_ID}` and checkpoint `{EXPECTED_CHECKPOINT_SHA256}` were verified.
The authoritative source validation reports 671 eligible automated components,
263 maximum-cardinality one-to-one same-frame matches, and 408 unmatched
automated components. Existing event-level and radius-150 review products are
not substitutes for this radius-100 same-frame component audit.
"""
    (p["output"] / "audit/UNMATCHED_COMPONENT_AUDIT.md").write_text(text)
    print(p["output"])
    return 0


def command_reproduce(args) -> int:
    p = paths(args); checks = verify_inputs(p)
    if args.dry_run:
        source = json.loads((p["source_validation"] / "summary.json").read_text())
        print(json.dumps({"status": "DRY_RUN", "canonical_checks": checks,
                          "reported_counts": source, "would_write": str(p["output"])}, indent=2))
        return 0
    initialize(p["output"])
    counts = reproduce(p["manual"], p["frames"], p["detections"], p["output"], args.seed)
    candidates = read_csv(p["output"] / "catalogs/unmatched_components.csv")
    groups = group_candidates(candidates, p["output"])
    model = read_csv(p["output"] / "catalogs/model_components.csv")
    coordinate = coordinate_diagnostic(candidates, model, p["manual"], p["detections"], p["output"])
    expected = counts == {
        "eligible_manual_objects": 407, "eligible_model_components": 671,
        "matched_pairs": 263, "unmatched_components": 408, "accounting_identity": True,
    }
    report = {**counts, "expected_canonical_accounting_reproduced": expected,
              "coordinate_diagnostic": coordinate}
    write_json(p["output"] / "audit/matching_reproduction.json", report)
    if not expected:
        raise RuntimeError(f"canonical counts differ; preserved actual result: {report}")
    if not coordinate["all_pass"]:
        raise RuntimeError("coordinate gate failed")
    print(json.dumps(report, indent=2))
    return 0


def command_sequences(args) -> int:
    p = paths(args)
    gate = p["output"] / "audit/matching_reproduction.json"
    if not gate.is_file() or not json.loads(gate.read_text()).get("coordinate_diagnostic", {}).get("all_pass"):
        raise RuntimeError("coordinate gate has not passed; run reproduce-matching first")
    candidates = read_csv(p["output"] / "catalogs/unmatched_components.csv")
    if args.dry_run:
        available = sum(Path(row["source_file"]).is_file() for row in candidates)
        print(json.dumps({"status": "DRY_RUN", "unmatched_components": len(candidates),
                          "target_images_available": available,
                          "estimated_atlas_pages": math.ceil(available / 4)}, indent=2))
        return 0
    stats = build_sequences(candidates, p["images"], p["detections"], p["output"], args.seed,
                            resume=args.resume or args.skip_valid_existing_results)
    write_json(p["output"] / "audit/sequence_summary.json", stats)
    make_forms(p["output"], args.seed)
    print(json.dumps(stats, indent=2))
    return 0


def command_bookkeeping(args) -> int:
    p = paths(args)
    candidates = read_csv(p["output"] / "catalogs/unmatched_components.csv")
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN", "packages": len(candidates)}, indent=2)); return 0
    make_bookkeeping(candidates, p["manual"], p["detections"], p["output"],
                     resume=args.resume or args.skip_valid_existing_results)
    print(f"bookkeeping packages={len(candidates)}")
    return 0


def command_ingest(args) -> int:
    p = paths(args)
    a = Path(args.reviewer_a or os.environ.get("REVIEWER_A_MORPHOLOGY", ""))
    b = Path(args.reviewer_b or os.environ.get("REVIEWER_B_MORPHOLOGY", ""))
    if not a.is_file() or not b.is_file():
        print("PENDING_HUMAN_REVIEW"); return 2
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN", "reviewer_A": str(a), "reviewer_B": str(b)}, indent=2)); return 0
    stats = ingest(a, b, p["output"])
    shutil.copy2(a, p["output"] / "review/completed_reviewer_A_morphology.csv")
    shutil.copy2(b, p["output"] / "review/completed_reviewer_B_morphology.csv")
    print(json.dumps(stats, indent=2)); return 0


def command_supplement(args) -> int:
    p = paths(args)
    if args.dry_run:
        rows = read_csv(p["output"] / "catalogs/unmatched_components.csv")
        print(json.dumps({"status": "DRY_RUN", "requested_sample": args.sample_size,
                          "available_candidates": len(rows)}, indent=2)); return 0
    selected = make_supplement(p["output"], args.sample_size, args.seed)
    print(f"Figure S1 candidates={len(selected)}"); return 0


def command_atlas(args) -> int:
    p = paths(args)
    if args.dry_run:
        count = len(read_csv(p["output"] / "catalogs/unmatched_components.csv"))
        print(json.dumps({"status": "DRY_RUN", "estimated_pages": math.ceil(count / 4)}, indent=2)); return 0
    print(json.dumps(make_atlas(p["output"]), indent=2)); return 0


def command_text(args) -> int:
    p = paths(args)
    counts = json.loads((p["output"] / "audit/matching_reproduction.json").read_text())
    if args.dry_run:
        print("DRY_RUN: interim PENDING_HUMAN_REVIEW text would be written"); return 0
    write_interim(p["output"], counts); print(p["output"] / "manuscript"); return 0


def command_figure3(args) -> int:
    p = paths(args)
    try:
        selected = select_figure3(p["output"])
    except RuntimeError as exc:
        print(str(exc)); return 2
    if not args.dry_run:
        render_figure3(p["output"], selected)
    print(json.dumps(selected, indent=2)); return 0


def command_status(args) -> int:
    p = paths(args)
    counts_path, seq_path = (p["output"] / "audit/matching_reproduction.json",
                             p["output"] / "audit/sequence_summary.json")
    counts = json.loads(counts_path.read_text()) if counts_path.is_file() else {}
    sequences = json.loads(seq_path.read_text()) if seq_path.is_file() else {}
    key = read_csv(p["output"] / "review/blind_key_private.csv") if (p["output"] / "review/blind_key_private.csv").is_file() else []
    forms = {
        name: (p["output"] / f"review/{name}.csv").is_file()
        for name in ("completed_reviewer_A_morphology", "completed_reviewer_B_morphology", "consensus_morphology")
    }
    status = {**counts, **sequences, "human_review_files": forms,
              "human_review_status": "COMPLETE" if forms["consensus_morphology"] else "PENDING_HUMAN_REVIEW",
              "morphology_packages": len(key)}
    print(json.dumps(status, indent=2)); return 0


def command_checks(args) -> int:
    p = paths(args)
    if args.dry_run:
        print("DRY_RUN: unit tests and output consistency checks would run"); return 0
    command = [sys.executable, "-m", "unittest", "tests.test_candidate_audit", "-v"]
    result = subprocess.run(command, cwd=p["repo"], text=True, capture_output=True)
    output_text = (result.stdout + "\n" + result.stderr).strip()
    checks = consistency_checks(p["output"])
    write_report(p["output"], " ".join(command), output_text, checks)
    print(output_text)
    print(f"consistency={sum(r['status'] == 'PASS' for r in checks)}/{len(checks)}")
    return 0 if result.returncode == 0 and all(row["status"] == "PASS" for row in checks) else 1


def common(parser):
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    parser.add_argument("--component-catalog")
    parser.add_argument("--manual-catalog")
    parser.add_argument("--frame-manifest")
    parser.add_argument("--image-manifest")
    parser.add_argument("--raw-image-root")
    parser.add_argument("--score-map-root")
    parser.add_argument("--source-validation")
    parser.add_argument("--output-root")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-valid-existing-results", action="store_true")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    commands = {
        "inventory": command_inventory, "reproduce-matching": command_reproduce,
        "build-sequences": command_sequences, "make-blinded-packages": command_sequences,
        "make-bookkeeping-packages": command_bookkeeping, "make-supplement": command_supplement,
        "make-atlas": command_atlas, "write-manuscript-text": command_text,
        "make-figure3": command_figure3, "status": command_status, "run-checks": command_checks,
    }
    for name, function in commands.items():
        item = sub.add_parser(name); common(item)
        if name == "make-supplement":
            item.add_argument("--sample-size", type=int, default=32)
        item.set_defaults(function=function)
    item = sub.add_parser("ingest-reviews"); common(item)
    item.add_argument("--reviewer-a"); item.add_argument("--reviewer-b")
    item.set_defaults(function=command_ingest)
    item = sub.add_parser("adjudicate"); common(item)
    item.add_argument("--adjudication", required=True)
    def run_adjudicate(args):
        p = paths(args)
        if args.dry_run:
            print("DRY_RUN: validate consensus/adjudication coverage"); return 0
        print(json.dumps(adjudicate(Path(args.adjudication), p["output"]), indent=2))
        return 0
    item.set_defaults(function=run_adjudicate)
    return root


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.function(args)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
