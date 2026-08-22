"""Blinding, review forms, validation, agreement, and consensus support."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import math
from pathlib import Path
import random
from typing import Any

from .utils import read_csv, write_csv

MORPHOLOGY = {"clear_ripple_like", "ambiguous", "non_ripple_or_artifact", "insufficient_information"}
CONFIDENCE = {"high", "medium", "low"}
ARTIFACT = {"star_or_subtraction_residual", "cloud", "image_edge_or_projection", "large_scale_wave", "auroral_or_airglow_background", "instrumental_feature", "noise_or_unstructured_texture", "other", "not_applicable"}
CATALOG_STATUS = {"unique_candidate", "duplicate", "fragment", "merged_event", "matching_error", "uncertain_bookkeeping"}


def deterministic_blind_ids(event_ids: list[str], seed: int) -> dict[str, str]:
    ordered=sorted(event_ids); rng=random.Random(seed); rng.shuffle(ordered)
    return {event_id:f"B{index+1:05d}" for index,event_id in enumerate(ordered)}


def randomized_forms(candidates: list[dict[str, Any]], output: Path, seed: int) -> None:
    first_fields=["blind_id","reviewer_id","morphology_label","confidence","visible_in_raw","visible_in_time_difference","visible_in_MAD","temporal_coherence","artifact_subtype","comments"]
    second_fields=["candidate_id","reviewer_id","bookkeeping_label","related_event_id","comments"]
    selected=[row for row in candidates if str(row.get("selected_for_review",True)).lower() in ("true","1")]
    for offset,name in enumerate(("A","B")):
        rng=random.Random(seed+offset); order=selected[:]; rng.shuffle(order)
        write_csv(output/f"review/reviewer_{name}_morphology.csv",[{"blind_id":row["blind_id"],"reviewer_id":name} for row in order],first_fields)
        rng.shuffle(order)
        write_csv(output/f"review/reviewer_{name}_bookkeeping.csv",[{"candidate_id":row["candidate_id"],"reviewer_id":name} for row in order],second_fields)


def _validate_unique(rows: list[dict[str,str]], id_field: str, expected: set[str], reviewer: str) -> None:
    ids=[row.get(id_field,"") for row in rows]
    duplicates=[item for item,count in Counter(ids).items() if count>1]
    if duplicates: raise ValueError(f"reviewer {reviewer} duplicate {id_field}: {duplicates[:5]}")
    missing=expected-set(ids); unexpected=set(ids)-expected
    if missing or unexpected: raise ValueError(f"reviewer {reviewer}: missing={len(missing)} unexpected={len(unexpected)}")
    for row in rows:
        if row.get("morphology_label") not in MORPHOLOGY: raise ValueError(f"invalid morphology label: {row.get('morphology_label')}")
        if row.get("confidence") not in CONFIDENCE: raise ValueError(f"invalid confidence: {row.get('confidence')}")
        if row.get("artifact_subtype") not in ARTIFACT: raise ValueError(f"invalid artifact subtype: {row.get('artifact_subtype')}")


def validate_bookkeeping_rows(rows: list[dict[str,str]], expected: set[str], reviewer: str) -> None:
    ids=[row.get("candidate_id","") for row in rows]
    duplicates=[item for item,count in Counter(ids).items() if count>1]
    missing=expected-set(ids); unexpected=set(ids)-expected
    if duplicates or missing or unexpected:
        raise ValueError(f"reviewer {reviewer} bookkeeping: duplicates={len(duplicates)} missing={len(missing)} unexpected={len(unexpected)}")
    invalid=[row.get("bookkeeping_label","") for row in rows if row.get("bookkeeping_label") not in CATALOG_STATUS]
    if invalid: raise ValueError(f"invalid reviewer {reviewer} bookkeeping label: {invalid[0]}")


def cohen_kappa(left: list[str], right: list[str]) -> tuple[float, float]:
    if len(left)!=len(right) or not left: return math.nan, math.nan
    agreement=sum(a==b for a,b in zip(left,right))/len(left)
    ca,cb=Counter(left),Counter(right); expected=sum(ca[k]*cb[k] for k in set(ca)|set(cb))/len(left)**2
    return agreement, (agreement-expected)/(1-expected) if expected<1 else (1.0 if agreement==1 else math.nan)


def ingest_reviews(manifest_path: Path, reviewer_a: Path, reviewer_b: Path, output: Path) -> dict[str,Any]:
    manifest=read_csv(manifest_path); selected=[row for row in manifest if row.get("selected_for_review","").lower() in ("true","1")]
    expected={row["blind_id"] for row in selected}; a=read_csv(reviewer_a); b=read_csv(reviewer_b)
    _validate_unique(a,"blind_id",expected,"A"); _validate_unique(b,"blind_id",expected,"B")
    aa={row["blind_id"]:row for row in a}; bb={row["blind_id"]:row for row in b}; labels_a=[aa[key]["morphology_label"] for key in sorted(expected)]; labels_b=[bb[key]["morphology_label"] for key in sorted(expected)]
    agreement,kappa=cohen_kappa(labels_a,labels_b); disagreements=[]
    for blind in sorted(expected):
        if aa[blind]["morphology_label"]!=bb[blind]["morphology_label"]:
            disagreements.append({"blind_id":blind,"reviewer_A_label":aa[blind]["morphology_label"],"reviewer_B_label":bb[blind]["morphology_label"],"consensus_label":"","adjudicator_id":"","adjudication_comments":""})
    write_csv(output/"review/adjudication_required.csv",disagreements)
    matrix=[]
    for la in sorted(MORPHOLOGY):
        for lb in sorted(MORPHOLOGY): matrix.append({"reviewer_A":la,"reviewer_B":lb,"count":sum(x==la and y==lb for x,y in zip(labels_a,labels_b))})
    write_csv(output/"tables/reviewer_confusion_matrix.csv",matrix)
    stats={"n_reviewed":len(expected),"raw_agreement_percent":100*agreement,"cohens_kappa":kappa,"n_disagreements":len(disagreements)}
    for label in sorted(MORPHOLOGY):
        stats[f"agreement_{label}_percent"]=100*sum((a==label)==(b==label) for a,b in zip(labels_a,labels_b))/len(labels_a) if labels_a else math.nan
    write_csv(output/"tables/reviewer_agreement.csv",[stats]); return stats


def finalize_consensus(manifest_path: Path, reviewer_a: Path, reviewer_b: Path, adjudication: Path,
                       output: Path, reviewer_a_bookkeeping: Path | None = None,
                       reviewer_b_bookkeeping: Path | None = None) -> tuple[dict[str,Any],list[dict[str,Any]]]:
    manifest=read_csv(manifest_path); selected=[row for row in manifest if row.get("selected_for_review","").lower() in ("true","1")]
    expected={row["blind_id"] for row in selected}; a=read_csv(reviewer_a); b=read_csv(reviewer_b); _validate_unique(a,"blind_id",expected,"A"); _validate_unique(b,"blind_id",expected,"B")
    aa={row["blind_id"]:row for row in a}; bb={row["blind_id"]:row for row in b}; adjudicated={row["blind_id"]:row for row in read_csv(adjudication)}
    by_blind={row["blind_id"]:row for row in selected}; consensus=[]
    for blind in sorted(expected):
        left,right=aa[blind]["morphology_label"],bb[blind]["morphology_label"]
        if left==right: label=left; source="reviewer_agreement"
        else:
            item=adjudicated.get(blind); label=item.get("consensus_label","") if item else ""
            if label not in MORPHOLOGY: raise ValueError(f"missing/invalid adjudication for {blind}")
            source="documented_adjudication"
        consensus.append({**by_blind[blind],"reviewer_A_morphology":left,"reviewer_B_morphology":right,"consensus_morphology":label,"consensus_source":source,"consensus_catalog_status":""})
    if reviewer_a_bookkeeping and reviewer_b_bookkeeping:
        ba=read_csv(reviewer_a_bookkeeping); bbk=read_csv(reviewer_b_bookkeeping); expected_candidates={row["candidate_id"] for row in selected}
        for rows,name in ((ba,"A bookkeeping"),(bbk,"B bookkeeping")):
            validate_bookkeeping_rows(rows,expected_candidates,name)
        left={row["candidate_id"]:row for row in ba}; right={row["candidate_id"]:row for row in bbk}
        adjud_by_candidate={row.get("candidate_id",""):row for row in adjudicated}
        for row in consensus:
            la=left[row["candidate_id"]]["bookkeeping_label"]; lb=right[row["candidate_id"]]["bookkeeping_label"]
            if la==lb: status=la
            else:
                status=adjud_by_candidate.get(row["candidate_id"],{}).get("consensus_catalog_status","")
                if status not in CATALOG_STATUS: raise ValueError(f"missing bookkeeping adjudication for {row['candidate_id']}")
            row["reviewer_A_catalog_status"]=la; row["reviewer_B_catalog_status"]=lb; row["consensus_catalog_status"]=status
    labels=[row["consensus_morphology"] for row in consensus]; n=len(labels); insufficient=labels.count("insufficient_information"); usable=n-insufficient
    counts={"clear_ripple_like":labels.count("clear_ripple_like"),"ambiguous":labels.count("ambiguous"),"non_ripple_or_artifact":labels.count("non_ripple_or_artifact")}
    weights=[1/max(float(row.get("inclusion_probability",1)),1e-12) for row in consensus]; usable_weight=sum(weight for row,weight in zip(consensus,weights) if row["consensus_morphology"]!="insufficient_information")
    def weighted_percent(label): return 100*sum(weight for row,weight in zip(consensus,weights) if row["consensus_morphology"]==label)/usable_weight if usable_weight else math.nan
    agreement,kappa=cohen_kappa([aa[key]["morphology_label"] for key in sorted(expected)],[bb[key]["morphology_label"] for key in sorted(expected)])
    dupfrag=sum(row.get("consensus_catalog_status") in {"duplicate","fragment"} for row in consensus)
    status_counts=Counter(row.get("consensus_catalog_status") for row in consensus)
    stats={"n_reviewed":n,"n_usable":usable,"n_clear":counts["clear_ripple_like"],"p_clear_percent":weighted_percent("clear_ripple_like"),"n_ambiguous":counts["ambiguous"],"p_ambiguous_percent":weighted_percent("ambiguous"),"n_artifact":counts["non_ripple_or_artifact"],"p_artifact_percent":weighted_percent("non_ripple_or_artifact"),"n_insufficient":insufficient,"n_duplicate":status_counts["duplicate"],"n_fragment":status_counts["fragment"],"n_merged":status_counts["merged_event"],"n_matching_error":status_counts["matching_error"],"n_duplicate_fragment":dupfrag,"p_duplicate_fragment_percent":100*dupfrag/n if n else math.nan,"raw_agreement_percent":100*agreement,"cohens_kappa":kappa,"weighted_estimates":any(float(row.get("inclusion_probability",1))<1 for row in consensus)}
    def wilson(count,total):
        if not total: return (math.nan,math.nan)
        z=1.959963984540054; p=count/total; denominator=1+z*z/total; center=(p+z*z/(2*total))/denominator; margin=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
        return 100*(center-margin),100*(center+margin)
    for prefix,count in (("clear",counts["clear_ripple_like"]),("ambiguous",counts["ambiguous"]),("artifact",counts["non_ripple_or_artifact"])):
        low,high=wilson(count,usable); stats[f"p_{prefix}_ci95_low"]=low; stats[f"p_{prefix}_ci95_high"]=high
    stats["ci_interpretation"]="Wilson intervals describe classification-proportion uncertainty; weighted point estimates use inverse inclusion probabilities and intervals are conservative unweighted rubric checks."
    if sum(counts.values())!=usable: raise AssertionError("morphology accounting does not sum to usable candidates")
    write_csv(output/"review/consensus_reviews.csv",consensus)
    write_csv(output/"tables/morphology_audit_overall.csv",[stats])
    write_csv(output/"tables/bookkeeping_audit.csv",[{key:value for key,value in stats.items() if key.startswith("n_duplicate") or key in {"n_fragment","n_merged","n_matching_error","p_duplicate_fragment_percent"}}])
    for field,name in (("season","candidate_audit_by_season.csv"),("duration_minutes","candidate_audit_by_duration.csv"),("max_score","candidate_audit_by_score_quartile.csv")):
        groups=[]
        for value in sorted({row[field] for row in consensus}):
            subset=[row for row in consensus if row[field]==value]; groups.append({field:value,"reviewed_candidates":len(subset),"clear_ripple_like":sum(row["consensus_morphology"]=="clear_ripple_like" for row in subset),"ambiguous":sum(row["consensus_morphology"]=="ambiguous" for row in subset),"artifact":sum(row["consensus_morphology"]=="non_ripple_or_artifact" for row in subset),"insufficient_information":sum(row["consensus_morphology"]=="insufficient_information" for row in subset),"duplicate":sum(row.get("consensus_catalog_status")=="duplicate" for row in subset),"fragment":sum(row.get("consensus_catalog_status")=="fragment" for row in subset)})
        write_csv(output/"tables"/name,groups)
        if field == "season": write_csv(output/"tables/morphology_audit_by_season.csv",groups)
    return stats,consensus
