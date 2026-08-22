# Human audit protocol for automated-only candidates

## Separation of tasks

The first pass is a blinded morphology assessment. Reviewers see only the
blind ID, whole-frame context, fixed local crops, raw images, adjacent-frame
differences, MAD-normalized images, and frame-relative times. They must not be
shown model scores, contours, footprints, manual points, season, timestamps,
event IDs, or suspected bookkeeping status. The second pass is a separate
catalog-bookkeeping assessment with overlays and identifiers revealed.

Reviewers work independently and do not discuss cases before submitting their
initial forms. Pilot cases are repeated after the rubric is frozen; pilot
judgments are not included unless resubmitted during the final review.

## First-pass morphology labels

- `clear_ripple_like`: localized, approximately parallel or quasi-periodic
  banded morphology, normally with at least two discernible bands, supported
  by spatial or temporal coherence and not more plausibly explained by an
  artifact.
- `ambiguous`: some banded or ripple-like morphology is present, but
  repetition, continuity, contrast, temporal behavior, or separation from
  background structures is insufficient for confident classification.
- `non_ripple_or_artifact`: the detection is more plausibly explained
  by stars, subtraction residuals, clouds, field-of-view effects, large-scale
  fronts, auroral structure, instrumental artifacts, or unstructured noise.
- `insufficient_information`: imagery is missing, corrupt, saturated, or otherwise
  inadequate for a meaningful judgment.

A candidate need not be clearly visible in the raw image alone. Confidence is
`high`, `medium`, or `low`. Artifact subtype is descriptive and does not
replace the morphology label.

## Second-pass catalog status

- `unique_candidate`: one automated representation with no evident catalog
  duplication or fragmentation.
- `duplicate`: substantially the same physical structure represented by
  another automated event over the same interval.
- `fragment`: one temporal/spatial portion of a longer automated event that
  was split by event construction.
- `merged_event`: one automated event combines two distinguishable events.
- `matching_error`: an apparently corresponding manual event exists and
  the locked matcher should be rechecked.
- `uncertain_bookkeeping`: the status cannot be determined confidently.

Morphology and bookkeeping are independent variables. A clear ripple-like
candidate may be a duplicate or fragment.

## Adjudication

All first-pass disagreements, including usable-versus-insufficient conflicts,
go to a third independent reviewer or documented reviewer consensus. No label
is resolved from model score, image statistics, confidence, or an algorithm.
Bookkeeping disagreements are handled separately. `matching_error` cases
trigger a coordinate/timestamp/software audit and are never silently removed.
