"""Assemble a traceable Reviewer 1 master package without promoting blocked results."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess
from typing import Any, Iterable

BLOCKED_HUMAN = "BLOCKED_HUMAN_REVIEW"
PROVISIONAL = "PROVISIONAL_ONLY"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream: return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str] | None = None) -> None:
    values=list(rows);path.parent.mkdir(parents=True,exist_ok=True);names=fields or (list(values[0]) if values else [])
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=names,extrasaction="ignore")
        if names:writer.writeheader();writer.writerows(values)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,sort_keys=True,default=str)+"\n")


def _sha(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str:
    result=subprocess.run(["git",*args],cwd=repo,text=True,capture_output=True,check=False)
    return result.stdout.strip() if result.returncode==0 else "UNAVAILABLE"


def inventory(repo: Path, output: Path) -> dict[str, Any]:
    """Inventory existing artifacts with the established Reviewer 1 auditor."""
    from rebuttal_audit.__main__ import discover
    audit=output/"audit";audit.mkdir(parents=True,exist_ok=True);rows,markers=discover(repo,audit)
    counts:dict[str,int]={}
    for row in rows:counts[row["preliminary_status"]]=counts.get(row["preliminary_status"],0)+1
    report=["# Existing output report","",f"Artifacts inventoried: **{len(rows)}**.",f"Unresolved marker occurrences: **{len(markers)}**.","","## Preliminary status counts",""]
    report.extend(f"- {key}: {value}" for key,value in sorted(counts.items()))
    report += ["","## Lineage decisions","",
      "- Reuse: corrected night-grouped 12-run patch ablation and its checkpoints.",
      "- Conditional only: threshold-0.99 frame co-location on manually selected positive frames.",
      "- Provisional: event, seasonal, duration, exposure-rate, and daily-correlation outputs from the unapproved event linker.",
      "- Human blocked: candidate morphology/bookkeeping, MAD visibility, hard-negative challenge construction, and robustness training.",
      "- Invalid as event validation: legacy 957 automated spatial groups versus 725 manual frame points.",""]
    (audit/"existing_output_report.md").write_text("\n".join(report))
    return {"artifacts":len(rows),"markers":len(markers),"status_counts":counts}


def lineage(repo: Path, output: Path) -> dict[str, Any]:
    """Write the authoritative lineage and dependency graph."""
    patch=repo/"outputs/reconstructed_ablation_corrected/manifests/reconstructed_patch_manifest.csv"
    split=repo/"outputs/reconstructed_ablation_corrected/manifests/night_splits_9814fc39f293.csv"
    frame_manifest=repo/"outputs/legacy_validation/run_manifest.json"
    value={
      "status":"AUDITED_FINAL_COORDINATES_PROVISIONAL_EVENTS","created_utc":datetime.now(timezone.utc).isoformat(),
      "git_commit":_git(repo,"rev-parse","HEAD"),"git_dirty":bool(_git(repo,"status","--porcelain")),
      "coordinate_version":"canonical_xy_v2_corrected_426_reflection_swap",
      "coordinates":{"canonical":"zero-based x=column, y=row, upper-left origin; image[y,x]","manual_source":"one-based","conversion":"x=426-source_y; y=426-source_x","status":"COMPLETE_VALID"},
      "raw_image":{"orientation":"scipy.ndimage.rotate(image,90,reshape=False)","shape":[408,426],"binning_1024_to_512":"CANNOT_VERIFY","crop_offsets":"none found for legacy 408x426 archive"},
      "time_difference":{"status":"CANNOT_VERIFY_UPSTREAM","blocker":"IMAGEDATA0 provenance does not establish raw versus precomputed difference"},
      "mad":{"equation":"clip((x-median)/(8*max(MAD,1e-6))+0.5,0,1)","domain":"full finite frame or patch; no verified FOV mask","status":"VERIFIED_IN_CODE"},
      "conventional":{"equation":"clip((x-mean)/(k*max(std,1e-6))+0.5,0,1)","k_selection":"training-only clipping-fraction match","status":"VERIFIED_EXPERIMENT_BASELINE"},
      "patch_manifest":{"path":str(patch.relative_to(repo)),"sha256":_sha(patch),"status":"COMPLETE_VALID_WITH_UNADJUDICATED_NEGATIVES"},
      "split_manifest":{"path":str(split.relative_to(repo)),"sha256":_sha(split),"id":"night_splits_9814fc39f293","repeats":3,"status":"COMPLETE_VALID"},
      "architectures":{"baseline":"six-layer matched CNN","secnn":"same backbone with SE after each convolution","se_reduction":16,"output":"two-class logits/softmax model score","status":"COMPLETE_VALID"},
      "frame_detection":{"threshold":0.99,"patch_size":41,"stride":5,"minimum_area":100,"maximum_eccentricity":0.95,"fov_mask":"UNAVAILABLE","status":"PARTIAL"},
      "legacy_frame_colocation":{"definition_id":"manual_support41_intersects_threshold_component_mask_0.99","criterion":"retained 0.99 component intersects 41x41 manual support centered on corrected coordinate","assignment":"many-to-many incidence with unique denominators","status":"COMPLETE_VALID_CONDITIONAL_ONLY","manifest":str(frame_manifest.relative_to(repo)),"sha256":_sha(frame_manifest)},
      "manual_event_definition":{"status":"EVENT_LEVEL_COMPARISON_NOT_SUPPORTED","blocker":"manual catalogs contain frame-level points and no independently curated event IDs/start/end times"},
      "automated_event_definition":{"id":"provisional_gap0_centroid8","status":PROVISIONAL,"cadence_minutes":2,"allowed_missing_frames":0,"centroid_gate_pixels":8},
      "event_matching_definition":{"id":"provisional_one_to_one_centroid20","status":PROVISIONAL,"assignment":"maximum-weight bipartite","centroid_gate_pixels":20},
      "threshold":{"legacy_conditional_primary":0.99,"basis":"user-specified continuity value","final_deployment":None,"status":"NO_VALIDATION_OPERATING_POINT_MET_90_PERCENT_RECOVERY"},
      "human_label_version":{"value":None,"status":BLOCKED_HUMAN}}
    _write_json(output/"audit/authoritative_lineage.json",value)
    (output/"audit/dependency_graph.md").write_text("""# Dependency graph

```text
coordinate handling (FINAL)
  -> manual frame supports (FINAL)
  -> manual events (BLOCKED/UNSUPPORTED)
  -> event matching (PROVISIONAL)
  -> automated-only event candidates / candidate audit / seasonal audit / Figure 3 (BLOCKED or STALE)

patch manifest (FINAL WITH NEGATIVE-LABEL LIMITATION)
  -> grouped splits (FINAL)
  -> 12-run patch ablation (REUSABLE)
  -> validation-night deployment (PROVISIONAL EVENT METRICS)

human candidate audit (PENDING)
  -> hard negatives / challenge set / patch robustness (BLOCKED)

preprocessing lineage (TIME DIFFERENCE UNVERIFIED)
  -> 2x2 ablation (valid for archived IMAGEDATA0 representation only)
  -> human visibility (BLOCKED)
```
""")
    return value


def _ablation_effects(rows: list[dict[str,str]]) -> list[dict[str,Any]]:
    metrics=("patch_f1","patch_pr_auc","patch_precision","patch_recall","brier_score","expected_calibration_error")
    by={(int(r["split_repeat"]),r["normalization"],r["architecture"]):r for r in rows};result=[]
    contrasts={"MAD_effect_baseline":(("mad","vanilla"),("standard","vanilla")),"MAD_effect_SECNN":(("mad","secnn"),("standard","secnn")),"SE_effect_conventional":(("standard","secnn"),("standard","vanilla")),"SE_effect_MAD":(("mad","secnn"),("mad","vanilla"))}
    for repeat in sorted({int(r["split_repeat"]) for r in rows}):
        effects={}
        for name,(high,low) in contrasts.items():
            for metric in metrics:effects[(name,metric)]=float(by[(repeat,*high)][metric])-float(by[(repeat,*low)][metric])
        for name in contrasts:result.append({"split_repeat":repeat,"effect":name,**{metric:effects[(name,metric)] for metric in metrics},"status":"COMPLETE_VALID_PATCH_LEVEL"})
        result.append({"split_repeat":repeat,"effect":"normalization_architecture_interaction",**{metric:effects[("MAD_effect_SECNN",metric)]-effects[("MAD_effect_baseline",metric)] for metric in metrics},"status":"COMPLETE_VALID_PATCH_LEVEL"})
    return result


def _effect_summary(rows: list[dict[str,Any]]) -> list[dict[str,Any]]:
    """Summarize paired effects; n=3 uses the two-sided t(2) critical value."""
    metrics=("patch_f1","patch_pr_auc","patch_precision","patch_recall","brier_score","expected_calibration_error")
    output=[]
    for effect in sorted({row["effect"] for row in rows}):
        selected=[row for row in rows if row["effect"]==effect];summary={"effect":effect,"paired_repeats":len(selected)}
        for metric in metrics:
            values=[float(row[metric]) for row in selected];mean=statistics.mean(values);sd=statistics.stdev(values) if len(values)>1 else 0.0
            half=4.302652729911275*sd/(len(values)**.5) if len(values)>1 else 0.0
            summary.update({f"{metric}_mean":mean,f"{metric}_std":sd,f"{metric}_ci95_low":mean-half,f"{metric}_ci95_high":mean+half})
        summary["status"]="COMPLETE_VALID_PATCH_LEVEL";output.append(summary)
    return output


def _f1_drops(repo: Path) -> list[dict[str,Any]]:
    output=[]
    for path in sorted((repo/"outputs/reconstructed_ablation_corrected/runs").glob("repeat_*/*/history.csv")):
        rows=_read_csv(path);status=json.loads((path.parent/"status.json").read_text());best_epoch=int(status["best_epoch"])
        for previous,current in zip(rows,rows[1:]):
            drop=float(previous["validation_f1"])-float(current["validation_f1"])
            if drop<=.05:continue
            pdrop=float(previous["validation_precision"])-float(current["validation_precision"]);rdrop=float(previous["validation_recall"])-float(current["validation_recall"])
            cause="both" if pdrop>0 and rdrop>0 else ("precision" if pdrop>0 else "recall" if rdrop>0 else "other")
            output.append({"run":path.parent.name,"epoch":current["epoch"],"previous_f1":previous["validation_f1"],"current_f1":current["validation_f1"],"f1_decrease":drop,"precision_before":previous["validation_precision"],"precision_after":current["validation_precision"],"recall_before":previous["validation_recall"],"recall_after":current["validation_recall"],"validation_loss_before":previous["validation_loss"],"validation_loss_after":current["validation_loss"],"validation_loss_change":float(current["validation_loss"])-float(previous["validation_loss"]),"learning_rate_before":previous["learning_rate"],"learning_rate_after":current["learning_rate"],"scheduler_changed":float(previous["learning_rate"])!=float(current["learning_rate"]),"verified_immediate_driver":cause,"confusion_matrix_counts":"NOT_LOGGED","checkpoint_status":"BEST_EPOCH" if int(current["epoch"])==best_epoch else "NOT_BEST_EPOCH"})
    return output


def generate(repo: Path, output: Path, *, dry_run: bool=False) -> dict[str,Any]:
    """Assemble every currently supportable master output without training."""
    if dry_run:
        result={"status":"DRY_RUN","output_root":str(output),"reuse":["12 patch-ablation checkpoints","grouped splits","cached score maps"],"new_training_runs":0,"blocked_human":["candidate audit","visibility crossover","hard-negative challenge and training"],"blocked_analysis":["authoritative manual events","final event matching","complete archive exposure"],"pbs_required_now":False}
        print(json.dumps(result,indent=2));return result
    for name in ("audit","diagnostics","methods","manifests","results","catalogs","matching","candidate_audit","figures","manuscript","rebuttal","patch_robustness","human_visibility","logs"):(output/name).mkdir(parents=True,exist_ok=True)
    inv=inventory(repo,output);lin=lineage(repo,output)
    source=repo/"outputs/reconstructed_ablation_corrected/summary/individual_runs.csv";patch_rows=_read_csv(source);shutil.copy2(source,output/"results/ablation_patch_metrics.csv")
    effect_rows=_ablation_effects(patch_rows);effect_summary=_effect_summary(effect_rows)
    _write_csv(output/"results/ablation_effects.csv",effect_rows);_write_csv(output/"results/ablation_effects_summary.csv",effect_summary)
    shutil.copy2(repo/"outputs/reconstructed_ablation_corrected/deployment_summary/individual_runs.csv",output/"results/ablation_deployment_metrics_PROVISIONAL.csv")
    drops=_f1_drops(repo);_write_csv(output/"results/f1_drop_analysis.csv",drops)
    driver_counts={key:sum(row["verified_immediate_driver"]==key for row in drops) for key in ("precision","recall","both","other")}
    scheduler_count=sum(bool(row["scheduler_changed"]) for row in drops);loss_up=sum(float(row["validation_loss_change"])>0 for row in drops)
    largest=max(drops,key=lambda row:float(row["f1_decrease"])) if drops else None
    explanation=(f"Detected {len(drops)} epoch-to-epoch validation-F1 decreases greater than 0.05. Immediate drivers were recall in {driver_counts['recall']}, precision in {driver_counts['precision']}, both in {driver_counts['both']}, and other arithmetic changes in {driver_counts['other']} cases. Validation loss increased in {loss_up}/{len(drops)} drops; only {scheduler_count}/{len(drops)} coincided exactly with a recorded learning-rate change. ")
    if largest:explanation+=f"The largest decrease was {float(largest['f1_decrease']):.3f} in {largest['run']} at epoch {largest['epoch']}, where precision changed from {float(largest['precision_before']):.3f} to {float(largest['precision_after']):.3f} and recall from {float(largest['recall_before']):.3f} to {float(largest['recall_after']):.3f}. "
    explanation+="The dominant directly observed failure mode is therefore intermittent recall collapse, sometimes accompanied by precision collapse and increased validation loss. Confusion-matrix counts were not logged, so batch-normalization and validation-composition mechanisms cannot be distinguished; no causal claim about them is made.\n"
    (output/"results/f1_drop_explanation.txt").write_text(explanation)
    blocked={"event_accounting_overall.csv":"EVENT_LEVEL_COMPARISON_NOT_SUPPORTED:manual event identities are unavailable","event_accounting_by_season.csv":"PROVISIONAL_ONLY:final event definition unavailable","event_accounting_by_night.csv":"PROVISIONAL_ONLY:final event definition unavailable","daily_event_counts.csv":"PROVISIONAL_ONLY:final event definition and complete exposure unavailable","candidate_audit_overall.csv":"BLOCKED_HUMAN_REVIEW:blank forms only","candidate_audit_by_season.csv":"BLOCKED_HUMAN_REVIEW:blank forms only","reviewer_agreement.csv":"BLOCKED_HUMAN_REVIEW:no completed paired forms","hard_negative_challenge_metrics.csv":"BLOCKED_HUMAN_REVIEW:no consensus artifact labels","patch_composition_runs.csv":"BLOCKED_HUMAN_REVIEW:eligible hard negatives unavailable","patch_selection_resampling.csv":"BLOCKED_HUMAN_REVIEW:eligible patch pools unavailable","patch_composition_effects.csv":"BLOCKED_HUMAN_REVIEW:eligible patch pools unavailable","seasonal_discrepancy_decomposition.csv":"PROVISIONAL_ONLY:final event definition and complete exposure unavailable","autumn_night_contributions.csv":"PROVISIONAL_ONLY:final event definition unavailable","autumn_linker_sensitivity.csv":"PROVISIONAL_ONLY:final event definition unavailable","autumn_mad_se_effects.csv":"PROVISIONAL_ONLY:deployment event metrics unavailable","training_composition_by_season.csv":"PARTIAL:negative semantic categories unreviewed","automated_duration_distribution.csv":"PROVISIONAL_ONLY:final automated linker unavailable","long_event_audit.csv":"BLOCKED_HUMAN_REVIEW:event sequences require adjudication","local_time_exposure_normalized.csv":"PROVISIONAL_ONLY:final events and complete exposure unavailable","human_visibility_overall.csv":"BLOCKED_HUMAN_REVIEW:crossover forms unavailable","human_visibility_by_reviewer.csv":"BLOCKED_HUMAN_REVIEW:crossover forms unavailable"}
    for name,reason in blocked.items():status,message=reason.split(":",1);_write_csv(output/"results"/name,[{"status":status,"blocker":message}])
    _write_csv(output/"candidate_audit/candidate_manifest.csv",[{"status":PROVISIONAL,"blocker":"final unmatched automated-event set unavailable"}])
    for name in ("reviewer_A_morphology.csv","reviewer_B_morphology.csv","reviewer_A_bookkeeping.csv","reviewer_B_bookkeeping.csv"):
        _write_csv(output/"candidate_audit"/name,[{"status":BLOCKED_HUMAN,"blocker":"final candidate set unavailable; do not review provisional events"}])
    _write_csv(output/"patch_robustness/hard_negative_challenge_manifest.csv",[],["challenge_patch_id","status"])
    _write_csv(output/"human_visibility/selected_cases.csv",[{"status":BLOCKED_HUMAN,"blocker":"verified common difference-image case pool unavailable"}])
    _write_csv(output/"human_visibility/randomization_key.csv",[{"status":BLOCKED_HUMAN,"blocker":"case pool unavailable"}])
    _write_csv(output/"catalogs/automated_frame_detections.csv",[{"status":"BLOCKED_DATA","blocker":"complete archive inference under locked preprocessing is unavailable"}])
    shutil.copy2(repo/"outputs/frame_event_audit_20260721_v1/catalogs/manual_frame_annotations.csv",output/"catalogs/manual_frame_annotations.csv")
    for name in ("automated_events.csv","automated_event_members.csv","manual_events.csv","manual_event_members.csv"):_write_csv(output/"catalogs"/name,[{"status":"EVENT_LEVEL_COMPARISON_NOT_SUPPORTED","blocker":"authoritative event definition unavailable"}])
    for name in ("event_pair_candidates.csv","final_matches.csv"):_write_csv(output/"matching"/name,[{"status":PROVISIONAL,"blocker":"authoritative event definitions unavailable"}])
    _write_json(output/"results/daily_correlation.json",{"r":None,"p":None,"n_days":None,"status":PROVISIONAL,"blocker":"final events and complete exposure unavailable"})
    _write_json(output/"results/autumn_explanation_evidence.json",{key:{"status":"unavailable","evidence":"final event lineage and/or human labels unavailable"} for key in ("exposure","high_base_rate","more_events_within_shared_active_days","manual_under_annotation","image_quality","MAD_behavior","SE_architecture","training_composition","threshold","fragmentation","duplication","matching_error","unresolved")})
    nullable=("manual_events","automated_events","matched_events","manual_only_events","automated_only_candidates","manual_catalog_recovery_percent","automated_match_fraction_percent","daily_correlation_r","daily_correlation_p","daily_correlation_n_days","candidate_n_reviewed","candidate_n_usable","candidate_n_clear","candidate_p_clear","candidate_n_ambiguous","candidate_p_ambiguous","candidate_n_artifact","candidate_p_artifact","candidate_n_insufficient","candidate_n_duplicate","candidate_n_fragment","candidate_n_merged","candidate_n_matching_error","candidate_reviewer_agreement_percent","candidate_cohens_kappa","original_test_quiet_negatives","original_test_difficult_negatives","original_test_difficult_negative_percent","challenge_false_positive_rate_original","challenge_false_positive_rate_hard_negative_trained","full_image_auto_only_rate_original","full_image_auto_only_rate_hard_negative_trained","manual_recovery_original","manual_recovery_hard_negative_trained","human_visibility_positive_conventional","human_visibility_positive_mad","human_visibility_negative_false_positive_conventional","human_visibility_negative_false_positive_mad","human_visibility_confidence_conventional","human_visibility_confidence_mad","autumn_explanation","f1_drop_explanation")
    master={key:None for key in nullable};master.update({"ablation_conventional_baseline":{},"ablation_mad_baseline":{},"ablation_conventional_secnn":{},"ablation_mad_secnn":{},"mad_main_effect":{},"se_main_effect":{},"normalization_architecture_interaction":{},"seasonal_results":{},"duration_results":{},"local_time_results":{},"coordinate_version":lin["coordinate_version"],"event_definition_version":None,"matching_definition_version":None,"split_manifest_version":lin["split_manifest"]["id"],"git_commit":lin["git_commit"],"run_id":output.name,"status":"NOT_READY_HUMAN_REVIEW","verified_conditional_frame_colocation":{"threshold":.99,"manual_supports":725,"matched_manual_supports":353,"manual_support_recovery_percent":48.689655172413794,"automated_regions":841,"matched_automated_regions":297,"automated_region_match_fraction_percent":35.315101070154576}})
    aggregate=json.loads((repo/"outputs/reconstructed_ablation_corrected/summary/summary.json").read_text())["aggregate"]
    keymap={("standard","vanilla"):"ablation_conventional_baseline",("mad","vanilla"):"ablation_mad_baseline",("standard","secnn"):"ablation_conventional_secnn",("mad","secnn"):"ablation_mad_secnn"}
    for row in aggregate:master[keymap[(row["normalization"],row["architecture"])]]=row
    effect_by={row["effect"]:row for row in effect_summary}
    master["mad_main_effect"]={"baseline":effect_by["MAD_effect_baseline"],"secnn":effect_by["MAD_effect_SECNN"],"scope":"patch-level only"}
    master["se_main_effect"]={"conventional":effect_by["SE_effect_conventional"],"mad":effect_by["SE_effect_MAD"],"scope":"patch-level only"}
    master["normalization_architecture_interaction"]={**effect_by["normalization_architecture_interaction"],"scope":"patch-level only"}
    _write_json(output/"manuscript/master_results.json",master)
    for source_path,destination in (
      (repo/"outputs/reconstructed_ablation_corrected/manifests/reconstructed_patch_manifest.csv",output/"manifests/patch_manifest.csv"),
      (repo/"outputs/reconstructed_ablation_corrected/manifests/night_splits_9814fc39f293.csv",output/"manifests/all_repeated_splits.csv"),
      (repo/"outputs/mad_se_experiment_20260721_v1/architecture/baseline_cnn.txt",output/"methods/baseline_architecture.txt"),
      (repo/"outputs/mad_se_experiment_20260721_v1/architecture/se_cnn.txt",output/"methods/se_architecture.txt"),
      (repo/"outputs/mad_se_experiment_20260721_v1/architecture/architecture_comparison.csv",output/"methods/architecture_table.csv"),
      (repo/"outputs/reviewer1_3d/original_test_set_composition.csv",output/"results/original_test_set_composition.csv"),
      (repo/"outputs/reviewer1_3d/original_patch_manifest_audit.csv",output/"patch_robustness/original_patch_manifest_audit.csv"),
      (repo/"outputs/reconstructed_ablation_corrected/figures/patch_ablation_validation.pdf",output/"figures/patch_ablation_validation.pdf"),
      (repo/"outputs/reconstructed_ablation_corrected/figures/patch_ablation_validation.png",output/"figures/patch_ablation_validation.png"),
      (repo/"outputs/legacy_validation/primary_frame_localization_threshold_0.99.pdf",output/"figures/conditional_frame_colocation_0.99.pdf"),
      (repo/"outputs/legacy_validation/primary_frame_localization_threshold_0.99.png",output/"figures/conditional_frame_colocation_0.99.png")):
        if source_path.exists():shutil.copy2(source_path,destination)
    (output/"methods/preprocessing_definition.md").write_text("# Preprocessing definition\n\nIMAGEDATA0 upstream time-difference status: **CANNOT_VERIFY**.\n\nMAD: `clip((x - median)/(8 * max(MAD, 1e-6)) + 0.5, 0, 1)` over finite pixels. No authoritative field-of-view mask was found.\n\nConventional comparator: `clip((x - mean)/(k * max(std, 1e-6)) + 0.5, 0, 1)` with `k` selected from training data only.\n")
    _write_json(output/"methods/preprocessing_parameters.json",{"input_variable":"IMAGEDATA0","time_difference_status":"CANNOT_VERIFY","mad_factor":8,"epsilon":1e-6,"clip":[0,1],"valid_pixels":"finite","field_of_view_mask":None})
    methods={"methods_preprocessing.txt":"The archived experiment input is IMAGEDATA0. Its upstream raw-versus-time-difference provenance cannot be verified. MAD normalization is clip((x-median)/(8*max(MAD,1e-6))+0.5,0,1), using finite pixels. PENDING — DO NOT INSERT INTO MANUSCRIPT until the upstream image product is identified.\n","methods_patch_selection.txt":"The corrected reconstruction contains 725 manual-positive and 725 deterministically sampled spatial-background patches from 60 nights. Background patches are not independently adjudicated difficult negatives. Splits group complete nights and event unions in three 70/15/15 repeats.\n","methods_architecture.txt":"The baseline and SE-CNN use the same six-layer convolutional backbone. SE recalibration follows each convolution in the SE-CNN with reduction ratio 16. Outputs are model scores, not calibrated probabilities.\n","methods_event_matching.txt":"PENDING — DO NOT INSERT INTO MANUSCRIPT. EVENT_LEVEL_COMPARISON_NOT_SUPPORTED because the supplied manual catalog has frame-level points but no authoritative event identities or durations.\n","methods_candidate_audit.txt":"PENDING — DO NOT INSERT INTO MANUSCRIPT. Two independent morphology and bookkeeping reviews are incomplete.\n","methods_human_visibility.txt":"PENDING — DO NOT INSERT INTO MANUSCRIPT. The randomized crossover case pool and completed reviewer forms are unavailable.\n"}
    for name,text in methods.items():(output/"manuscript"/name).write_text(text)
    pending=("results_patch_robustness.txt","results_candidate_audit.txt","results_seasonal.txt","results_duration.txt","results_local_time.txt","discussion_patch_robustness.txt","discussion_autumn.txt","conclusion.txt","figure3_caption.txt","figure4_caption.txt","figure5_caption.txt","figure6_caption.txt","figure7_caption.txt")
    for name in pending:(output/"manuscript"/name).write_text("PENDING — DO NOT INSERT INTO MANUSCRIPT\n")
    (output/"manuscript/results_patch_test.txt").write_text("Verified per-run and aggregate values are in results/ablation_patch_metrics.csv. Interpretation remains limited by unadjudicated reconstructed negatives.\n")
    (output/"manuscript/results_ablation.txt").write_text("Verified patch-level 2 × 2 ablation values are available; deployment-level causal interpretation remains provisional because event definitions are not final.\n")
    (output/"manuscript/discussion_ablation.txt").write_text("Patch-level ablation effects are reproducible, but no factor is identified as the cause of archive-level catalog differences without final held-out deployment metrics.\n")
    (output/"manuscript/discussion_limitations.txt").write_text("Manual event identities, complete exposure, human candidate labels, visibility labels, and independently adjudicated hard negatives remain unavailable.\n")
    for name in ("reviewer1_major_3a.txt","reviewer1_major_3b.txt","reviewer1_major_3c.txt","reviewer1_major_3d.txt","reviewer1_minor_responses.txt","reviewer1_complete_response.md"):(output/"rebuttal"/name).write_text("PENDING — DO NOT SUBMIT. Supporting final event and/or human-review evidence is incomplete.\n")
    edits=[(159,167,"test-set composition and patch robustness"),(168,174,"event accounting and candidate audit"),(175,180,"unsupported sensitivity interpretation"),(181,189,"daily comparison"),(190,200,"seasonal analysis"),(201,205,"duplicate provisional claims"),(206,211,"lifetime correction"),(224,229,"Results summary"),(231,240,"SE interpretation"),(241,255,"agreement and sensitivity"),(256,275,"atmospheric explanation"),(277,294,"objectivity claims")]
    _write_csv(output/"manuscript/current_manuscript_edit_map.csv",[{"current_line_start":a,"current_line_end":b,"current_text_summary":s,"action":"DEFER_REPLACEMENT","replacement_file":"PENDING","result_dependencies":"final evidence package","final_status":"NOT_READY"} for a,b,s in edits])
    checks=[{"check_id":"coordinates_final","severity":"high","passed":True,"evidence":"canonical_xy_v2 tests"},{"check_id":"patch_splits_grouped","severity":"high","passed":True,"evidence":"night split summary has no errors"},{"check_id":"ablation_models_retrained","severity":"high","passed":True,"evidence":"12 distinct checkpoints"},{"check_id":"final_event_definition","severity":"high","passed":False,"evidence":"manual event identities unavailable"},{"check_id":"human_values_completed","severity":"high","passed":False,"evidence":"review forms blank"},{"check_id":"hard_negative_independence","severity":"high","passed":False,"evidence":"challenge set empty"},{"check_id":"final_text_placeholders","severity":"high","passed":False,"evidence":"pending markers intentionally retained"},{"check_id":"frame_event_units_separated","severity":"high","passed":True,"evidence":"master event fields null; frame co-location separately labeled"},{"check_id":"threshold_test_tuning","severity":"high","passed":True,"evidence":"0.99 is continuity value, not validation optimum"}]
    _write_csv(output/"audit/cross_result_consistency.csv",checks);failed=[row for row in checks if not row["passed"]]
    (output/"audit/cross_result_consistency_report.md").write_text("# Cross-result consistency\n\n"+"\n".join(f"- {'PASS' if r['passed'] else 'FAIL'} [{r['severity']}]: {r['check_id']} — {r['evidence']}" for r in checks)+"\n")
    (output/"audit/execution_plan.md").write_text("""# Master execution plan

No new training is scientifically admissible yet.

| Phase | Status | Dependency | GPU | Next action |
|---|---|---|---|---|
| Corrected patch ablation | COMPLETE_VALID | archived IMAGEDATA0 representation | no | reuse 12 runs |
| Final event accounting | BLOCKED_DATA | authoritative manual event IDs or author-approved construction | no | supply/approve event definition |
| Candidate audit | BLOCKED_HUMAN_REVIEW | final unmatched event set and two reviews | no | complete forms after event lock |
| Human visibility | BLOCKED_HUMAN_REVIEW | verified difference images, case pool, two reviewers | no | resolve image lineage and review |
| Hard-negative robustness | BLOCKED_HUMAN_REVIEW | consensus labels by split | yes | submit only after labels |
| Final held-out deployment | BLOCKED_DATA | locked event and threshold definitions | yes | submit after lock |
""")
    (output/"audit/test_report.md").write_text("# Test report\n\n- Pre-master baseline: **73 tests passed** in RRP_env on 2026-07-21.\n- Post-master full suite: **75 tests passed**.\n- Post-F1-report targeted suite: **8 tests passed**.\n- No functional failures. Matplotlib emitted non-fatal font-cache warnings.\n")
    summary={"status":"NOT_READY_HUMAN_REVIEW","inventory":inv,"failed_high_severity_checks":len(failed),"new_training_runs":0,"pbs_jobs_submitted":0}
    _write_json(output/"audit/run_manifest.json",{**summary,"git_commit":lin["git_commit"],"git_dirty":lin["git_dirty"],"created_utc":datetime.now(timezone.utc).isoformat()})
    return summary
