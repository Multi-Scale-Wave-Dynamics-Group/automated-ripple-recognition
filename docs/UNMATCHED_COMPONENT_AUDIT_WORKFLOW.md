# Canonical unmatched-component visual audit

This workflow audits the image-plane components retained by
`canonical_timediff_mad_r100clip_threshold095_20260723` that did not receive a
maximum-cardinality one-to-one same-frame match to an eligible manual
41-by-41-pixel support. It does not construct temporal events and it does not
interpret an absent manual match as a morphology label.

Set `OUTPUT_ROOT` to a new versioned directory. Optional input overrides are
`REPO_ROOT`, `RAW_IMAGE_ROOT`, `CANONICAL_CONFIG`, `CANONICAL_CHECKPOINT`,
`CANONICAL_COMPONENT_CATALOG`, `MANUAL_CATALOG_PATH`, and `SCORE_MAP_ROOT`.
Repository-relative canonical defaults are discovered when overrides are
absent.

```bash
python -m ripple_candidate_audit inventory \
  --config configs/canonical_inference_r100clip_threshold095.json \
  --output-root "$OUTPUT_ROOT"

python -m ripple_candidate_audit reproduce-matching \
  --config configs/canonical_inference_r100clip_threshold095.json \
  --output-root "$OUTPUT_ROOT"

python -m ripple_candidate_audit build-sequences \
  --output-root "$OUTPUT_ROOT" --resume

python -m ripple_candidate_audit make-bookkeeping-packages \
  --output-root "$OUTPUT_ROOT" --resume

python -m ripple_candidate_audit make-supplement \
  --sample-size 32 --seed 42 --output-root "$OUTPUT_ROOT"

python -m ripple_candidate_audit make-atlas \
  --output-root "$OUTPUT_ROOT"

python -m ripple_candidate_audit write-manuscript-text \
  --output-root "$OUTPUT_ROOT"
```

All commands accept `--dry-run`, `--resume`, and
`--skip-valid-existing-results`. The matching command must pass the canonical
accounting and coordinate gates before sequence rendering can start.

The first-stage morphology forms contain only blind IDs and empty human
judgment fields. Reviewers should receive `review/blinded_morphology/` and
their assigned morphology form, but not `review/blind_key_private.csv`,
component catalogs, bookkeeping panels, or the other reviewer's form.

After independent forms are complete:

```bash
python -m ripple_candidate_audit ingest-reviews \
  --reviewer-a "$REVIEWER_A_MORPHOLOGY" \
  --reviewer-b "$REVIEWER_B_MORPHOLOGY" \
  --output-root "$OUTPUT_ROOT"
```

Disagreements are written to `review/adjudication_required.csv`. They must be
resolved through a documented third review or reviewer discussion; model
score, confidence, season, and manual proximity are not adjudicators.

Until consensus review is complete, the audit status is
`PENDING_HUMAN_REVIEW`, Figure 3 selection is blocked, and no candidate
morphology percentages are produced.
