"""Command-line interface for event reconciliation and human audit."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

from .catalogs import extract_frame_detections, image_manifest_for_manual_nights, load_manual_points
from .candidates import build_candidate_manifest
from .coordinates import in_bounds
from .events import link_events
from .figures import build_review_packages, coordinate_grid, make_audited_figure3
from .manuscript import write_complete, write_pending
from .matching import accounting, candidate_pairs, one_to_one_match
from .reviews import finalize_consensus, ingest_reviews, randomized_forms
from .utils import initialize_output, load_config, provenance, read_csv, resolve_path, write_csv, write_json


def _paths(config: dict[str,Any]) -> tuple[Path,Path]:
    repo=Path(os.environ.get("REPO_ROOT") or config.get("paths",{}).get("repo_root") or Path.cwd()).resolve()
    output=Path(os.environ.get("OUTPUT_ROOT") or config.get("paths",{}).get("output_root") or "outputs/ripple_audit"); output=(output if output.is_absolute() else repo/output).resolve()
    initialize_output(output); return repo,output


def _value_path(repo: Path, config: dict[str,Any], env: str, required: bool=True) -> Path|None:
    aliases={"TIME_DIFFERENCE_ROOT":"difference_image_root","MAD_IMAGE_ROOT":"normalized_image_root","AUTOMATED_DETECTION_PATH":"automated_catalog_path"}
    value=os.environ.get(env) or config.get("paths",{}).get(env.lower()) or config.get("paths",{}).get(aliases.get(env,""))
    if value is None:
        if required: raise FileNotFoundError(f"missing {env}")
        return None
    path=Path(value); path=path if path.is_absolute() else repo/path
    if required and not path.exists(): raise FileNotFoundError(f"{env} not found: {path}")
    return path.resolve()


def _manual_paths(repo:Path,config:dict[str,Any])->list[Path]:
    env=os.environ.get("MANUAL_CATALOG_PATH")
    values=env.split(os.pathsep) if env else config.get("paths",{}).get("manual_catalog_path",[])
    if isinstance(values,str): values=[values]
    paths=[Path(value) if Path(value).is_absolute() else repo/value for value in values]
    if not paths or any(not path.exists() for path in paths): raise FileNotFoundError(f"manual catalogs unavailable: {paths}")
    return [path.resolve() for path in paths]


def _write_run(output:Path,stage:str,config:dict[str,Any],repo:Path,status:str,extra:dict[str,Any]|None=None)->dict[str,Any]:
    record={"stage":stage,"status":status,**provenance(repo,config,int(config.get("seed",731))),**(extra or {})}; write_json(output/f"runs/{stage}.json",record); return record


def command_audit(args)->int:
    config=load_config(args.config); repo,output=_paths(config)
    required=[("RAW_IMAGE_ROOT",True),("SCORE_MAP_ROOT",True),("TIME_DIFFERENCE_ROOT",False),("MAD_IMAGE_ROOT",False),("AUTOMATED_DETECTION_PATH",False),("MODEL_CHECKPOINT",False)]
    inventory=[]
    for name,must in required:
        try: path=_value_path(repo,config,name,must); inventory.append({"input":name,"path":str(path) if path else "","exists":bool(path and path.exists()),"required":must})
        except Exception as exc: inventory.append({"input":name,"path":"","exists":False,"required":must,"error":str(exc)})
    for path in _manual_paths(repo,config): inventory.append({"input":"MANUAL_CATALOG_PATH","path":str(path),"exists":True,"required":True})
    write_csv(output/"diagnostics/path_inventory.csv",inventory)
    status="DRY_RUN" if args.dry_run else ("BLOCKED" if any(row["required"] and not row["exists"] for row in inventory) else "COMPLETED")
    _write_run(output,"audit",config,repo,status,{"intended_outputs":["diagnostics/coordinate_audit.csv","catalogs/*events.csv","matching/event_pair_candidates.csv","audit/*forms.csv"]})
    print(json.dumps({"status":status,"output_root":str(output),"inventory":inventory},indent=2)); return 0 if status!="BLOCKED" else 2


def _prepare_manual(config,repo,output):
    raw=_value_path(repo,config,"RAW_IMAGE_ROOT",True); manual=load_manual_points(_manual_paths(repo,config),raw,output/"diagnostics/manual_catalog_failures.csv")
    images=image_manifest_for_manual_nights(manual,raw); write_csv(output/"catalogs/manual_frame_annotations.csv",manual); write_csv(output/"catalogs/image_manifest.csv",images); return manual,images


def command_coordinates(args)->int:
    config=load_config(args.config); repo,output=_paths(config); manual,images=_prepare_manual(config,repo,output); score_root=_value_path(repo,config,"SCORE_MAP_ROOT",True)
    import numpy as np
    from skimage.measure import label,regionprops
    from ripple_rebuttal.manual_validation import smooth_hamming
    cache={path.stem:path for path in score_root.rglob("*.npz")}; selected=[]; audit=[]
    for row in manual:
        nearest=""; path=cache.get(row["frame_id"])
        if path:
            with np.load(path) as stored: score=smooth_hamming(stored["score_grid"],int(row["image_height"]),int(row["image_width"]))
            regions=regionprops(label(score>float(config["frame_detection"]["model_score_threshold"])),intensity_image=score)
            distances=[math.hypot(float(row["centroid_x"])-region.weighted_centroid[1],float(row["centroid_y"])-region.weighted_centroid[0]) for region in regions]
            nearest=min(distances) if distances else ""
        item={"manual_detection_id":row["manual_detection_id"],"frame_id":row["frame_id"],"source_x":row["source_x"],"source_y":row["source_y"],"converted_x":row["centroid_x"],"converted_y":row["centroid_y"],"image_width":row["image_width"],"image_height":row["image_height"],"transformation_applied":row["transformation_applied"],"in_bounds":row["in_bounds"],"nearest_automated_region_distance":nearest,"source_filename":row["source_filename"],"legacy_x":row["source_y"],"legacy_y":float(row["image_width"])-float(row["source_x"])}
        audit.append(item)
        if len(selected)<8 and nearest!="": selected.append(item)
    write_csv(output/"diagnostics/coordinate_audit.csv",audit); coordinate_grid(selected,output)
    bad=sum(str(row["in_bounds"]).lower() not in ("true","1") for row in audit); status="COMPLETED" if bad==0 else "FAILED"
    _write_run(output,"validate-coordinates",config,repo,status,{"rows":len(audit),"out_of_bounds":bad}); print(output/"diagnostics/coordinate_audit.csv"); return 0 if bad==0 else 1


def command_events(args)->int:
    config=load_config(args.config); repo,output=_paths(config)
    if args.dry_run:
        _write_run(output,"build-events",config,repo,"DRY_RUN",{"intended_outputs":["catalogs/automated_events.csv","catalogs/manual_events.csv"]}); return 0
    coord=output/"runs/validate-coordinates.json"
    if not coord.exists() or json.loads(coord.read_text())["status"]!="COMPLETED": raise RuntimeError("coordinate validation must complete before event construction")
    manual=read_csv(output/"catalogs/manual_frame_annotations.csv"); images=read_csv(output/"catalogs/image_manifest.csv"); score=_value_path(repo,config,"SCORE_MAP_ROOT",True); options=config["frame_detection"]
    auto,failures=extract_frame_detections(images,score,output,threshold=float(options["model_score_threshold"]),minimum_area=int(options["minimum_cluster_area"]),maximum_eccentricity=float(options["maximum_eccentricity"]),patch_size=int(options["patch_size"]),stride=int(options["sliding_window_stride"]),image_height=int(options["image_height"]),image_width=int(options["image_width"]))
    write_csv(output/"catalogs/automated_frame_detections.csv",auto)
    event=config["event_building"]
    autos,auto_members=link_events(auto,id_field="automated_cluster_id",prefix="automated_event",cadence_minutes=float(event["cadence_minutes"]),maximum_missing_frames=int(event["maximum_missing_frames"]),maximum_displacement=float(event["maximum_centroid_displacement"]),minimum_spatial_overlap=float(event["minimum_spatial_overlap"]),minimum_frame_count=int(event["minimum_frame_count"]))
    manuals,manual_members=link_events(manual,id_field="manual_detection_id",prefix="manual_event",cadence_minutes=float(event["cadence_minutes"]),maximum_missing_frames=int(event["maximum_missing_frames"]),maximum_displacement=float(event["maximum_centroid_displacement"]),minimum_frame_count=int(event["minimum_frame_count"]))
    write_csv(output/"catalogs/automated_events.csv",autos); write_csv(output/"catalogs/automated_event_members.csv",auto_members); write_csv(output/"catalogs/manual_events.csv",manuals); write_csv(output/"catalogs/manual_event_members.csv",manual_members)
    _write_run(output,"build-events",config,repo,"COMPLETED_WITH_FAILURES" if failures else "COMPLETED",{"manual_events":len(manuals),"automated_events":len(autos),"frame_failures":len(failures)}); print(f"manual={len(manuals)} automated={len(autos)}"); return 0


def command_match(args)->int:
    config=load_config(args.config); repo,output=_paths(config); manual=read_csv(output/"catalogs/manual_events.csv"); auto=read_csv(output/"catalogs/automated_events.csv"); mm=read_csv(output/"catalogs/manual_event_members.csv"); am=read_csv(output/"catalogs/automated_event_members.csv"); options=config["matching"]
    pair_options=dict(maximum_timestamp_separation=float(options["maximum_timestamp_separation_minutes"]),centroid_distance_threshold=float(options["centroid_distance_threshold"]),support_size=int(options["manual_support_box_size"]),minimum_spatial_frames=int(options["minimum_spatially_corresponding_frames"]),minimum_spatial_fraction=float(options["minimum_spatial_match_fraction"]),minimum_temporal_overlap_fraction=float(options["minimum_temporal_overlap_fraction"]),minimum_overlap_measure=float(options.get("minimum_overlap_measure",0)))
    pairs=candidate_pairs(manual,auto,mm,am,**pair_options); one_to_one_match(pairs); write_csv(output/"matching/event_pair_candidates.csv",pairs)
    final_pairs=[row for row in pairs if row["final_match"]]; write_csv(output/"matching/final_one_to_one_matches.csv",final_pairs)
    overall=accounting(manual,auto,pairs)[0]; write_csv(output/"tables/event_accounting.csv",[overall]); write_csv(output/"tables/event_accounting_by_season.csv",accounting(manual,auto,pairs,"season")); write_csv(output/"tables/event_accounting_by_night.csv",accounting(manual,auto,pairs,"observing_night"))
    matched_manual={row["manual_event_id"] for row in final_pairs}
    write_csv(output/"catalogs/manual_only_events.csv",[row for row in manual if row["event_id"] not in matched_manual])
    sensitivity=[]
    for distance in config["sensitivity"]["matching_distance_pixels"]:
        trial=candidate_pairs(manual,auto,mm,am,**{**pair_options,"centroid_distance_threshold":float(distance)}); one_to_one_match(trial); sensitivity.append({"centroid_distance_threshold":distance,"manual_events":len(manual),"automated_events":len(auto),"eligible_pairs":sum(row["candidate_pair"] for row in trial),"matched_events":sum(row["final_match"] for row in trial)})
    write_csv(output/"tables/matching_sensitivity.csv",sensitivity); _write_run(output,"match-events",config,repo,"COMPLETED",overall); print(json.dumps(overall,indent=2)); return 0


def command_packages(args)->int:
    config=load_config(args.config); repo,output=_paths(config); manual=read_csv(output/"catalogs/manual_events.csv"); auto=read_csv(output/"catalogs/automated_events.csv"); pairs=read_csv(output/"matching/event_pair_candidates.csv")
    for row in pairs: row["final_match"]=row["final_match"].lower() in ("true","1")
    images=read_csv(output/"catalogs/image_manifest.csv"); manifest_path=output/"catalogs/automated_only_candidate_events.csv"
    if manifest_path.exists() and (args.package_start is not None or args.manifest_only):
        candidates=read_csv(manifest_path)
        for row in candidates: row["selected_for_review"]=str(row["selected_for_review"]).lower() in ("true","1")
    else:
        candidates=build_candidate_manifest(manual,auto,pairs,images,seed=int(config["seed"]),maximum_review=config["review"].get("maximum_review_candidates"),review_all=bool(config["review"].get("review_all_candidates",False))); write_csv(manifest_path,candidates)
    if args.dry_run: _write_run(output,"build-review-packages",config,repo,"DRY_RUN",{"candidate_count":len(candidates),"selected":sum(row["selected_for_review"] for row in candidates)}); return 0
    selected=[row for row in candidates if row["selected_for_review"]]; pilot=sorted(selected,key=lambda row:(row["season"],float(row["max_score"]),float(row["duration_minutes"])))[:int(config["review"]["pilot_size"])]; write_csv(output/"review/pilot_manifest.csv",pilot)
    randomized_forms(candidates,output,int(config["seed"]));
    if args.manifest_only:
        _write_run(output,"build-review-packages",config,repo,"MANIFEST_COMPLETED",{"candidate_count":len(candidates),"selected_for_review":len(selected)}); print(f"candidates={len(candidates)} selected={len(selected)}"); return 0
    start=args.package_start or 0; batch=selected[start:start+args.package_count] if args.package_count else selected[start:]
    count=build_review_packages(batch,read_csv(output/"catalogs/automated_event_members.csv"),images,read_csv(output/"catalogs/manual_event_members.csv"),output,crop_size=int(config["review"]["crop_size"]));
    for row in candidates:
        png=output/f"review/blinded/{row['blind_id']}.png"
        if png.exists(): row["audit_package_path"]=str(png.resolve())
    write_csv(manifest_path,candidates)
    total=sum((output/f"review/blinded/{row['blind_id']}.png").exists() for row in selected); status="COMPLETED" if total==len(selected) else "PARTIAL"
    _write_run(output,"build-review-packages",config,repo,status,{"candidate_count":len(candidates),"selected_for_review":len(selected),"packages_created_this_batch":count,"packages_created_total":total}); print(f"candidates={len(candidates)} selected={len(selected)} batch={count} total={total}"); return 0


def command_forms(args)->int:
    config=load_config(args.config); repo,output=_paths(config); candidates=read_csv(output/"catalogs/automated_only_candidate_events.csv"); randomized_forms(candidates,output,int(config["seed"])); _write_run(output,"generate-review-forms",config,repo,"COMPLETED"); return 0


def command_ingest(args)->int:
    config=load_config(args.config); repo,output=_paths(config); a=Path(args.reviewer_a or os.environ.get("REVIEWER_A_LABELS", "")); b=Path(args.reviewer_b or os.environ.get("REVIEWER_B_LABELS", ""))
    if not a.is_file() or not b.is_file(): _write_run(output,"ingest-reviews",config,repo,"PENDING_HUMAN_REVIEW"); print("PENDING_HUMAN_REVIEW"); return 2
    stats=ingest_reviews(output/"catalogs/automated_only_candidate_events.csv",a,b,output)
    adjudication=Path(args.adjudication or os.environ.get("ADJUDICATION_LABELS",""))
    if stats["n_disagreements"] and not adjudication.exists(): _write_run(output,"ingest-reviews",config,repo,"PENDING_ADJUDICATION",stats); print(json.dumps(stats,indent=2)); return 0
    if not adjudication.exists():
        write_csv(adjudication:=output/"review/empty_adjudication.csv",[])
    ba=Path(args.reviewer_a_bookkeeping) if args.reviewer_a_bookkeeping else None; bb=Path(args.reviewer_b_bookkeeping) if args.reviewer_b_bookkeeping else None
    final,consensus=finalize_consensus(output/"catalogs/automated_only_candidate_events.csv",a,b,adjudication,output,ba,bb); record=_write_run(output,"ingest-reviews",config,repo,"COMPLETED",final); overall=read_csv(output/"tables/event_accounting.csv")[0]; write_complete(output,overall,final,record); print(json.dumps(final,indent=2)); return 0


def command_manuscript(args)->int:
    config=load_config(args.config); repo,output=_paths(config); rows=read_csv(output/"tables/event_accounting.csv") if (output/"tables/event_accounting.csv").exists() else []
    audit_path=output/"tables/morphology_audit_overall.csv"
    if audit_path.exists() and (output/"review/consensus_reviews.csv").exists():
        prov=_write_run(output,"write-manuscript-text",config,repo,"COMPLETED"); write_complete(output,rows[0],read_csv(audit_path)[0],prov); return 0
    prov=_write_run(output,"write-manuscript-text",config,repo,"PENDING_HUMAN_REVIEW"); write_pending(output,rows[0] if rows else None,prov); print("PENDING_HUMAN_REVIEW"); return 0


def command_figure3(args)->int:
    config=load_config(args.config); repo,output=_paths(config); consensus_path=output/"review/consensus_reviews.csv"
    if not consensus_path.exists(): _write_run(output,"make-figure3",config,repo,"PENDING_HUMAN_REVIEW"); print("PENDING_HUMAN_REVIEW"); return 2
    selected=make_audited_figure3(read_csv(consensus_path),read_csv(output/"catalogs/automated_event_members.csv"),read_csv(output/"catalogs/image_manifest.csv"),read_csv(output/"catalogs/manual_event_members.csv"),output); _write_run(output,"make-figure3",config,repo,"COMPLETED",{"selected_examples":len(selected)}); return 0


def parser()->argparse.ArgumentParser:
    root=argparse.ArgumentParser(); sub=root.add_subparsers(dest="command",required=True)
    commands={"audit":command_audit,"validate-coordinates":command_coordinates,"build-events":command_events,"build-automated-events":command_events,"build-manual-events":command_events,"match-events":command_match,"build-review-packages":command_packages,"make-review-packages":command_packages,"generate-review-forms":command_forms,"summarize":command_manuscript,"make-figure3":command_figure3,"write-manuscript-text":command_manuscript}
    for name,function in commands.items():
        item=sub.add_parser(name); item.add_argument("--config",required=True); item.add_argument("--dry-run",action="store_true")
        if name in {"build-review-packages","make-review-packages"}:
            item.add_argument("--manifest-only",action="store_true"); item.add_argument("--package-start",type=int); item.add_argument("--package-count",type=int)
        item.set_defaults(function=function)
    item=sub.add_parser("ingest-reviews"); item.add_argument("--config",required=True); item.add_argument("--reviewer-a"); item.add_argument("--reviewer-b"); item.add_argument("--reviewer-a-bookkeeping"); item.add_argument("--reviewer-b-bookkeeping"); item.add_argument("--adjudication"); item.add_argument("--dry-run",action="store_true"); item.set_defaults(function=command_ingest)
    return root


def main(argv=None)->int:
    args=parser().parse_args(argv); return args.function(args)
