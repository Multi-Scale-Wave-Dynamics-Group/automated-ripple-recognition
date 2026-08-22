from __future__ import annotations

from pathlib import Path
from typing import Any


def write_interim(output: Path, counts: dict[str, Any]) -> None:
    n_total, n_match, n_unmatched = (counts["eligible_model_components"], counts["matched_pairs"],
                                     counts["unmatched_components"])
    methods = """PENDING_HUMAN_REVIEW

Automated components that did not receive a one-to-one same-frame match to an
eligible manual 41 x 41-pixel support were designated unmatched automated
candidates. The correspondence graph contained a positive edge when a clipped
canonical component mask and manual support had nonzero overlap in the same
frame; maximum-cardinality one-to-one assignment was then applied. Review
materials contain the original intensity image, signed two-minute difference,
and full-frame MAD-normalized difference for the target and adjacent frames.
Model scores, contours, manual annotations, season, date, and candidate status
are hidden during first-stage morphology review. Morphology and catalog
bookkeeping are recorded in separate, independently randomized forms. Human
classification fields remain blank pending independent review.
"""
    results = f"""PENDING_HUMAN_REVIEW — DO NOT CLAIM "MANY"

Under the canonical same-frame matching procedure, {n_total} eligible
automated components were retained, of which {n_match} received a one-to-one
manual-object match and {n_unmatched} remained unmatched. These unmatched
components are treated as unadjudicated automated candidates rather than
confirmed non-ripple classifications or additional ripple events. No morphology
percentage is reported before independent review and documented adjudication.
"""
    replacement = f"""The canonical same-frame comparison retained {n_unmatched}
automated components without a one-to-one manual-object match. These
components are described as unadjudicated candidates because absence from the
manual catalog does not establish whether a component represents ripple-like
morphology, an ambiguous structure, or a non-ripple artifact. Standardized
blinded review packages were prepared for systematic human assessment.
"""
    figure3 = """Figure 3. Representative frames from independently audited automated
components that did not receive a one-to-one same-frame manual-object match
under the canonical correspondence rule. Columns show the original intensity
image, signed two-minute difference before MAD normalization, MAD-normalized
difference, and smoothed model-score contours with catalog annotations. Orange
outlines indicate eligible manual 41 x 41-pixel supports, and blue outlines
and stars indicate the automated component. The operational component
threshold is a strict model score greater than 0.95; lower contours, when
shown, are visualization levels only. The consensus audit classification is
shown above each row. Absence of a manual match does not by itself establish
that a component is either a newly identified ripple or a false detection.

PENDING_HUMAN_REVIEW — caption must not be attached to a final Figure 3 until
consensus classifications and deterministic selections are available.
"""
    figures1 = """Figure S1. Stratified examples of unadjudicated unmatched automated
components sampled across season, model-score quartile, component area, and
distance from the image center. Each example shows the original intensity
image, signed two-minute difference, MAD-normalized difference, and component
and manual-support overlays. The examples illustrate the range of candidate
morphologies and do not assign human morphology classifications.
"""
    atlas = """Complete candidate atlas. Standardized original-image, signed
two-minute-difference, MAD-normalized, and overlay panels for every unmatched
automated component with usable imagery. Candidate absence from the manual
catalog is not a human morphology classification.
"""
    response = f"""DO NOT INSERT FINAL PERCENTAGES UNTIL HUMAN REVIEW IS COMPLETE

Response: We thank the reviewer for requesting visual examples. We reproduced
the canonical same-frame one-to-one object comparison, under which
{n_unmatched} of {n_total} eligible automated components did not receive a
manual-object match. We refer to these as unmatched automated components or
unadjudicated automated candidates rather than additional ripple events or
confirmed non-ripple classifications. We prepared standardized blinded sequences showing the
original image, signed two-minute difference, MAD-normalized image, and
adjacent frames for independent review. The former claim that visual
inspection confirms that "many" additional detections are weak ripples has
been removed. Exact counts and percentages will be inserted only after two
reviewers complete the morphology assessment and disagreements are resolved
through documented adjudication.
"""
    files = {
        "manuscript/candidate_audit_methods.txt": methods,
        "manuscript/candidate_audit_results.txt": results,
        "manuscript/current_manuscript_replacement.txt": replacement,
        "manuscript/figure3_caption.txt": figure3,
        "manuscript/figureS1_caption.txt": figures1,
        "manuscript/candidate_atlas_caption.txt": atlas,
        "rebuttal/reviewer1_comment_3a_response.txt": response,
    }
    for relative, text in files.items():
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.strip() + "\n")
