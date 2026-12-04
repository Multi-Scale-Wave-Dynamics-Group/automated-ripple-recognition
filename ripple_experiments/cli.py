"""CLI for controlled MAD/SE and blinded visibility experiments."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

from ripple_rebuttal.splits import repeated_group_splits,validate_splits
from ripple_rebuttal.utils import git_provenance,load_config,package_versions,write_csv,write_json

from .models import write_architecture_outputs
from .training import run_all
from .visibility import crossover_schedule,select_cases,write_schedule_and_forms


MASTER_COLUMNS=["split_repeat","random_seed","normalization","architecture","threshold_strategy","selected_threshold","test_patch_count","patch_precision","patch_recall","patch_f1","patch_pr_auc","patch_specificity","brier_score","expected_calibration_error","usable_test_hours","manual_events","automated_events","matched_events","manual_catalog_recovery","automated_match_fraction","automated_only_candidates","automated_only_per_100_hours","spring_automated_only_per_100_hours","summer_automated_only_per_100_hours","autumn_automated_only_per_100_hours","winter_automated_only_per_100_hours","training_time","inference_time","parameter_count","checkpoint_path","status"]


def _config(path): return load_config(Path(path))


def _repo(config): return Path(os.environ.get("REPO_ROOT") or ".").resolve()


def _output(config,repo):
    value=Path(os.environ.get("OUTPUT_ROOT") or config.get("output_root","outputs/mad_se_experiment")); root=value if value.is_absolute() else repo/value
    for relative in ("architecture","manifests","ablation","tables","figures","human_visibility/private","manuscript","runs","logs"):(root/relative).mkdir(parents=True,exist_ok=True)
    return root


def _path(config,repo,key,env=None,required=False):
    value=os.environ.get(env or key.upper()) or config.get(key)
    if value in (None,""): return None
    path=Path(value); path=path if path.is_absolute() else repo/path
    if required and not path.exists(): raise FileNotFoundError(f"{key} not found: {path}")
    return path.resolve()


def _record(root,name,status,config,extra=None):
    value={"status":status,"configuration":config,"versions":package_versions(),**git_provenance(),**(extra or {})}; write_json(root/f"runs/{name}.json",value); return value


def command_audit(args):
    config=_config(args.config); repo=_repo(config); output=_output(config,repo); write_architecture_outputs(output/"architecture")
    raw=_path(config,repo,"raw_image_root","RAW_IMAGE_ROOT",True); patches=_path(config,repo,"patch_manifest","PATCH_DATA_ROOT",False)
    if os.environ.get("PATCH_DATA_ROOT") and Path(os.environ["PATCH_DATA_ROOT"]).is_dir(): patches=_path(config,repo,"patch_manifest",None,True)
    patch_rows=list(csv.DictReader(patches.open())) if patches and patches.is_file() else []
    image_count=len({row.get("source_filename") for row in patch_rows}); windows_per_image=((408-41)//5+1)*((426-41)//5+1)
    status="BLOCKED_INPUT_PROVENANCE" if config["input_representation"]["status"]!="verified" else ("DRY_RUN" if args.dry_run else "COMPLETED")
    extra={"raw_image_root":str(raw),"patch_manifest":str(patches) if patches else "","patch_count":len(patch_rows),"source_image_count":image_count,"observing_night_count":len({row.get('observing_night_id') for row in patch_rows}),"expected_training_runs":4*int(config["splits"]["repeats"]),"estimated_full_image_windows_per_model_repeat":image_count*windows_per_image,"expected_human_review_cases":120,"blocker":config["input_representation"].get("blocker","")}
    _record(output,"audit",status,config,extra); print(json.dumps({"status":status,**extra},indent=2)); return 2 if status.startswith("BLOCKED") else 0


def command_splits(args):
    config=_config(args.config); repo=_repo(config); output=_output(config,repo); source=_path(config,repo,"patch_manifest","PATCH_MANIFEST",True)
    rows=list(csv.DictReader(source.open())); options=config["splits"]
    split_rows=repeated_group_splits(rows,options["seasons"],repeats=int(options["repeats"]),seed=int(config["seed"]),fractions=options["fractions"])
    summary=validate_splits(split_rows)
    if args.dry_run: _record(output,"create-splits","DRY_RUN",config,{"input_rows":len(rows),"expected_output_rows":len(split_rows),"integrity":summary}); print(json.dumps(summary,indent=2)); return 0
    # One file per repeat plus a combined immutable manifest.
    for repeat in range(int(options["repeats"])): write_csv(output/f"manifests/split_{repeat+1:02d}.csv",[row for row in split_rows if int(row["repeat_number"])==repeat])
    write_csv(output/"manifests/all_repeated_splits.csv",split_rows); write_json(output/"manifests/split_integrity.json",summary)
    _record(output,"create-splits","COMPLETED",config,{"input_rows":len(rows),"output_rows":len(split_rows),"integrity":summary}); print(output/"manifests/all_repeated_splits.csv"); return 0


def _blocked_master(config,output,status):
    rows=[]
    for repeat in range(int(config["splits"]["repeats"])):
        for normalization in ("standard","mad"):
            for architecture in ("baseline","se_cnn"):
                row={name:"NA" for name in MASTER_COLUMNS}; row.update({"split_repeat":repeat+1,"random_seed":int(config["seed"])+repeat,"normalization":normalization,"architecture":architecture,"threshold_strategy":"legacy_0.99_and_validation_selected","status":status}); rows.append(row)
    write_csv(output/"tables/mad_se_master_summary.csv",rows,MASTER_COLUMNS)
    columns=" & ".join(name.replace("_"," ") for name in MASTER_COLUMNS); lines=["\\begin{tabular}{"+"l"*len(MASTER_COLUMNS)+"}",columns+" \\\\ \\hline"]
    lines += [" & ".join(str(row[name]) for name in MASTER_COLUMNS)+" \\\\" for row in rows]; lines.append("\\end{tabular}")
    (output/"tables/mad_se_master_summary.tex").write_text("\n".join(lines)+"\n")


def command_ablation(args):
    config=_config(args.config); repo=_repo(config); output=_output(config,repo)
    if config["input_representation"]["status"]!="verified":
        status="NOT_RUN_UNVERIFIED_COMMON_INPUT"; _blocked_master(config,output,status)
        _record(output,"run-ablation",status,config,{"expected_runs":4*int(config["splits"]["repeats"]),"completed_runs":0,"blocker":config["input_representation"]["blocker"]}); print(status); return 2
    manifest=output/"manifests/all_repeated_splits.csv"
    if not manifest.exists(): raise FileNotFoundError("run create-splits before run-ablation")
    results=run_all(config,manifest,output/"ablation",device="auto")
    _record(output,"run-ablation","COMPLETED",config,{"expected_runs":len(results),"completed_runs":sum(row["status"]=="COMPLETED" for row in results)}); return 0


def command_evaluate(args):
    config=_config(args.config); repo=_repo(config); output=_output(config,repo); status="NOT_RUN_NO_CONTROLLED_CHECKPOINTS"
    _record(output,args.command,status,config); print(status); return 2


def command_visibility_pool(args):
    config=_config(args.config); repo=_repo(config); output=_output(config,repo); source=_path(config,repo,"case_pool_input","VISIBILITY_CASE_POOL",False)
    experiment=_config(config["source_experiment_config"])
    if experiment["input_representation"]["status"]!="verified" or config.get("reference_negatives_status")!="verified" or not source:
        blockers=[]
        if experiment["input_representation"]["status"]!="verified": blockers.append("common time-difference input is unverified")
        if config.get("reference_negatives_status")!="verified": blockers.append("reference negative controls are unverified")
        if not source: blockers.append("case_pool_input is missing")
        status="NOT_RUN_VISIBILITY_INPUT_BLOCKED"; _record(output,"build-visibility-pool",status,config,{"blockers":blockers}); print(status+": "+"; ".join(blockers)); return 2
    pool=list(csv.DictReader(source.open())); selected=select_cases(pool,positive_count=int(config["target_positive_cases"]),negative_count=int(config["target_negative_cases"]),seed=int(config["seed"]))
    write_csv(output/"human_visibility/case_pool.csv",pool); write_csv(output/"human_visibility/selected_cases.csv",selected)
    _record(output,"build-visibility-pool","COMPLETED",config,{"selected_cases":len(selected)}); return 0


def command_visibility_sessions(args):
    config=_config(args.config); repo=_repo(config); output=_output(config,repo); selected=output/"human_visibility/selected_cases.csv"
    if not selected.exists(): _record(output,"make-visibility-sessions","NOT_RUN_NO_SELECTED_CASES",config); print("NOT_RUN_NO_SELECTED_CASES"); return 2
    cases=list(csv.DictReader(selected.open())); schedule=crossover_schedule(cases,reviewers=tuple(config["reviewers"]),seed=int(config["seed"])); write_schedule_and_forms(schedule,output)
    _record(output,"make-visibility-sessions","PENDING_HUMAN_REVIEW",config,{"selected_cases":len(cases),"packages_expected":len(schedule)}); print("PENDING_HUMAN_REVIEW"); return 0


def command_ingest(args):
    config=_config(args.config); repo=_repo(config); output=_output(config,repo); paths=[args.reviewer_a_session1,args.reviewer_a_session2,args.reviewer_b_session1,args.reviewer_b_session2]
    if any(not value or not Path(value).is_file() for value in paths): _record(output,"ingest-visibility-reviews","PENDING_HUMAN_REVIEW",config); print("PENDING_HUMAN_REVIEW"); return 2
    _record(output,"ingest-visibility-reviews","NOT_IMPLEMENTED_PENDING_VALID_FORMS",config); return 2


def command_manuscript(args):
    config=_config(args.config); repo=_repo(config); output=_output(config,repo)
    (output/"manuscript/ablation_methods.txt").write_text("DRAFT — EXECUTION BLOCKED: A controlled 2 x 2 factorial design will compare conventional and MAD normalization with one common CNN backbone in which SE gates are the only architectural toggle. All models will be trained from scratch on identical observing-night-grouped splits, examples, augmentations, optimizer settings, and seeds. Thresholds will be selected on validation nights and locked before held-out testing.\n")
    (output/"manuscript/human_visibility_methods.txt").write_text("DRAFT — STUDY NOT YET RUN: Two independent reviewers will evaluate held-out cases in a randomized two-session crossover study, with each case shown once under conventional normalization and once under MAD normalization. Condition identity, model metadata, reference class, season, and catalog status will be hidden.\n")
    (output/"manuscript/ablation_results.txt").write_text("RESULTS_NOT_AVAILABLE — CONTROLLED TRAINING BLOCKED BY UNVERIFIED INPUT PROVENANCE\n")
    (output/"manuscript/human_visibility_results.txt").write_text("RESULTS_PENDING_HUMAN_REVIEW\n")
    (output/"manuscript/reviewer1_comment_3b_response.txt").write_text("PENDING_HUMAN_REVIEW — DO NOT SUBMIT\n\nThe repository audit found that the existing baseline CNN and SE-CNN do not share a controlled backbone and that the provenance of the supplied IMAGEDATA0 input as a time-difference product cannot be verified. We therefore do not report the existing confounded runs as evidence for MAD or SE effects. Controlled retraining and the blinded crossover study remain pending resolution of the documented input and reference-control blockers.\n")
    _record(output,"write-manuscript-text","PENDING_REQUIRED_EXPERIMENTS",config); print("PENDING_REQUIRED_EXPERIMENTS"); return 0


def parser():
    root=argparse.ArgumentParser(); sub=root.add_subparsers(dest="command",required=True)
    commands={"audit":command_audit,"create-splits":command_splits,"run-ablation":command_ablation,"evaluate-patches":command_evaluate,"evaluate-full-images":command_evaluate,"summarize-ablation":command_evaluate,"build-visibility-pool":command_visibility_pool,"make-visibility-sessions":command_visibility_sessions,"analyze-visibility":command_evaluate,"write-manuscript-text":command_manuscript}
    for name,function in commands.items():
        item=sub.add_parser(name); item.add_argument("--config",required=True); item.add_argument("--visibility-config"); item.add_argument("--dry-run",action="store_true"); item.set_defaults(function=function)
    item=sub.add_parser("ingest-visibility-reviews"); item.add_argument("--config",required=True); item.add_argument("--reviewer-a-session1"); item.add_argument("--reviewer-a-session2"); item.add_argument("--reviewer-b-session1"); item.add_argument("--reviewer-b-session2"); item.add_argument("--dry-run",action="store_true"); item.set_defaults(function=command_ingest)
    return root


def main(argv=None):
    args=parser().parse_args(argv); return args.function(args)
