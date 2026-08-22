"""Pending-safe manuscript output generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .utils import write_csv, write_json


def write_pending(output: Path, accounting: dict[str,Any] | None, provenance: dict[str,Any]) -> None:
    accounting=accounting or {}
    values={
        "status":"PENDING_HUMAN_REVIEW",
        "manual_events":accounting.get("manual_events"),"automated_events":accounting.get("automated_events"),
        "matched_events":accounting.get("matched_event_pairs"),"manual_only_events":accounting.get("manual_only_events"),
        "automated_only_candidates":accounting.get("automated_only_candidates"),
        "manual_catalog_recovery_percent":100*float(accounting["manual_catalog_recovery"]) if accounting.get("manual_catalog_recovery") not in (None,"") else None,
        "automated_match_fraction_percent":100*float(accounting["automated_match_fraction"]) if accounting.get("automated_match_fraction") not in (None,"") else None,
        "n_reviewed":None,"n_usable":None,"n_clear":None,"p_clear_percent":None,"n_ambiguous":None,"p_ambiguous_percent":None,
        "n_artifact":None,"p_artifact_percent":None,"n_insufficient":None,"n_duplicate_fragment":None,
        "p_duplicate_fragment_percent":None,"raw_agreement_percent":None,"cohens_kappa":None,
        "event_definition_config":provenance.get("configuration",{}).get("event_building"),
        "matching_config":provenance.get("configuration",{}).get("matching"),
        "coordinate_convention":"zero-based x=column left-to-right, y=row top-to-bottom; archive manual mapping (width-source_y,width-source_x)",
        "run_id":output.name,"git_commit":provenance.get("git_commit"),
    }
    write_json(output/"manuscript/event_audit_values.json",values)
    (output/"manuscript/results_paragraph.txt").write_text("RESULTS_PENDING_HUMAN_REVIEW\n")
    (output/"manuscript/methods_paragraph.txt").write_text(
        "Automated-only candidate events were defined as automated temporal events not selected in the locked one-to-one manual–automated event assignment. Reviewers receive independently randomized, blinded first-pass panels containing raw, adjacent-frame time-difference, and MAD-normalized imagery without scores, contours, catalog annotations, season, or event identity. Two reviewers independently classify event morphology as clear ripple-like, ambiguous, non-ripple/artifact, or insufficient information. In a separate revealed second pass, catalog bookkeeping is classified as unique, duplicate, fragment, merged event, matching error, or uncertain. Disagreements require documented consensus or independent adjudication. Pre-adjudication agreement is summarized by raw agreement and Cohen's kappa.\n")
    (output/"manuscript/reviewer_response.txt").write_text("PENDING_HUMAN_REVIEW: The reviewer response cannot be completed until two independent reviews and adjudication are ingested.\n")
    rows=[{"quantity":key,"value":value} for key,value in values.items() if key not in {"event_definition_config","matching_config"}]
    write_csv(output/"manuscript/event_and_audit_table.csv",rows)
    latex="\\begin{tabular}{ll}\nQuantity & Value \\\\ \\hline\n"+"\n".join(f"{row['quantity'].replace('_',' ')} & {row['value']} \\\\" for row in rows)+"\n\\end{tabular}\n"
    (output/"manuscript/event_and_audit_table.tex").write_text(latex)


def write_complete(output: Path, accounting: dict[str,Any], audit: dict[str,Any], provenance: dict[str,Any]) -> None:
    audit=dict(audit)
    for key in ("n_reviewed","n_usable","n_clear","n_ambiguous","n_artifact","n_insufficient","n_duplicate_fragment"):
        audit[key]=int(float(audit[key]))
    for key in ("p_clear_percent","p_ambiguous_percent","p_artifact_percent","p_duplicate_fragment_percent","raw_agreement_percent","cohens_kappa"):
        audit[key]=float(audit[key])
    audit["weighted_estimates"]=str(audit.get("weighted_estimates","")).lower() in ("true","1")
    values={"manual_events":int(accounting["manual_events"]),"automated_events":int(accounting["automated_events"]),"matched_events":int(accounting["matched_event_pairs"]),"manual_only_events":int(accounting["manual_only_events"]),"automated_only_candidates":int(accounting["automated_only_candidates"]),"manual_catalog_recovery_percent":100*float(accounting["manual_catalog_recovery"]),"automated_match_fraction_percent":100*float(accounting["automated_match_fraction"]),**audit,"event_definition_config":provenance["configuration"]["event_building"],"matching_config":provenance["configuration"]["matching"],"coordinate_convention":"zero-based x=column left-to-right, y=row top-to-bottom; archive manual mapping (width-source_y,width-source_x)","run_id":output.name,"git_commit":provenance["git_commit"]}
    write_json(output/"manuscript/event_audit_values.json",values)
    sample="a stratified random sample of " if audit.get("weighted_estimates") else "all "
    weighted=" Percentages are weighted estimates." if audit.get("weighted_estimates") else ""
    paragraph=(f"Using the event and one-to-one matching criteria defined in Sect. [X], the manual catalog contained {values['manual_events']} events and the automated catalog contained {values['automated_events']} events, of which {values['matched_events']} were matched. This corresponds to a manual-catalog recovery of {values['manual_catalog_recovery_percent']:.1f}% and an automated match fraction of {values['automated_match_fraction_percent']:.1f}%. The comparison left {values['manual_only_events']} manual-only events and {values['automated_only_candidates']} automated-only candidate events. Two reviewers independently assessed {sample}{audit['n_reviewed']} automated-only candidates using sequences of original, time-difference, and MAD-normalized images.{weighted} Among the {audit['n_usable']} candidates with usable imagery, {audit['n_clear']} ({audit['p_clear_percent']:.1f}%) were classified by consensus as clear ripple-like structures, {audit['n_ambiguous']} ({audit['p_ambiguous_percent']:.1f}%) as ambiguous, and {audit['n_artifact']} ({audit['p_artifact_percent']:.1f}%) as non-ripple structures or artifacts; {audit['n_insufficient']} candidates contained insufficient information. Independently of morphology, {audit['n_duplicate_fragment']} ({audit['p_duplicate_fragment_percent']:.1f}%) candidates were identified as duplicate or fragmented representations of another automated event. Pre-adjudication reviewer agreement was {audit['raw_agreement_percent']:.1f}%, with Cohen's kappa = {audit['cohens_kappa']:.2f}. Representative frames from audited events are shown in Figure 3.\n")
    (output/"manuscript/results_paragraph.txt").write_text(paragraph)
    response=(f"Response: We thank the reviewer for requesting visual evidence and agree that the original statement was based on an insufficiently documented inspection. Before conducting the review, we corrected and validated the coordinate handling and defined quantitative spatial and temporal criteria for event construction and one-to-one manual-automated matching. The revised catalogs contained {values['manual_events']} manual events and {values['automated_events']} automated events, with {values['matched_events']} matched pairs.\n\nWe then independently reviewed {audit['n_reviewed']} automated-only candidates using randomized, blinded sequences of the original, time-difference, and MAD-normalized images. Two reviewers classified each candidate using a predefined morphology rubric, after which catalog overlays were revealed to identify duplicates, fragments, and matching errors. Among candidates with usable imagery, {audit['p_clear_percent']:.1f}% were classified as clear ripple-like structures, {audit['p_ambiguous_percent']:.1f}% as ambiguous, and {audit['p_artifact_percent']:.1f}% as non-ripple structures or artifacts. Pre-adjudication reviewer agreement was {audit['raw_agreement_percent']:.1f}% (Cohen's kappa = {audit['cohens_kappa']:.2f}). Separately, {audit['p_duplicate_fragment_percent']:.1f}% of candidates were identified as duplicate or fragmented event representations. Figure 3 now presents examples from the principal audit categories. We have removed the assumption that every automated-only candidate represents a previously missed ripple event.\n")
    (output/"manuscript/reviewer_response.txt").write_text(response)
    table_rows=[
        {"quantity":"manual events","value":values["manual_events"]},{"quantity":"automated events","value":values["automated_events"]},
        {"quantity":"matches","value":values["matched_events"]},{"quantity":"manual-only","value":values["manual_only_events"]},
        {"quantity":"automated-only","value":values["automated_only_candidates"]},{"quantity":"manual recovery (%)","value":f"{values['manual_catalog_recovery_percent']:.1f}"},
        {"quantity":"automated match fraction (%)","value":f"{values['automated_match_fraction_percent']:.1f}"},
        {"quantity":"reviewed candidates","value":audit["n_reviewed"]},{"quantity":"clear ripple-like","value":audit["n_clear"]},
        {"quantity":"ambiguous","value":audit["n_ambiguous"]},{"quantity":"artifact","value":audit["n_artifact"]},
        {"quantity":"insufficient","value":audit["n_insufficient"]},{"quantity":"duplicate/fragment","value":audit["n_duplicate_fragment"]},
        {"quantity":"percent agreement","value":f"{audit['raw_agreement_percent']:.1f}"},{"quantity":"Cohen's kappa","value":f"{audit['cohens_kappa']:.2f}"},
    ]
    write_csv(output/"manuscript/event_and_audit_table.csv",table_rows)
    latex="\\begin{tabular}{lr}\nQuantity & Value \\\\ \\hline\n"+"\n".join(f"{row['quantity']} & {row['value']} \\\\" for row in table_rows)+"\n\\end{tabular}\n"
    (output/"manuscript/event_and_audit_table.tex").write_text(latex)
