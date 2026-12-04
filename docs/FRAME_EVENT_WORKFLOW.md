# Reproducible frame-to-event and human-audit workflow

Run from the repository root with the project environment active. Paths may be
set in `configs/event_audit.yaml` or overridden with `REPO_ROOT`,
`RAW_IMAGE_ROOT`, `TIME_DIFFERENCE_ROOT`, `MAD_IMAGE_ROOT`, `SCORE_MAP_ROOT`,
`MANUAL_CATALOG_PATH`, `AUTOMATED_DETECTION_PATH`, `MODEL_CHECKPOINT`, and
`OUTPUT_ROOT`. Original catalogs are never overwritten.

```bash
# 1. Inputs, schemas, provenance, and intended outputs
python -m ripple_audit audit --config configs/event_audit.yaml --dry-run

# 2. Mandatory coordinate gate
python -m ripple_audit validate-coordinates --config configs/event_audit.yaml

# 3. Frame detections and temporally linked catalogs
python -m ripple_audit build-automated-events --config configs/event_audit.yaml
python -m ripple_audit build-manual-events --config configs/event_audit.yaml

# `build-events` is the efficient combined equivalent when both catalogs are
# derived from the supplied frame-level sources.
python -m ripple_audit build-events --config configs/event_audit.yaml

# 4. Candidate pairs and maximum-weight one-to-one assignment
python -m ripple_audit match-events --config configs/event_audit.yaml

# 5. Candidate manifest and blank, independently randomized forms
python -m ripple_audit make-review-packages \
  --config configs/event_audit.yaml --manifest-only
python -m ripple_audit generate-review-forms --config configs/event_audit.yaml

# 6. Resumable package generation (repeat with non-overlapping ranges)
python -m ripple_audit make-review-packages \
  --config configs/event_audit.yaml --package-start 0 --package-count 500

# 7. Independent review ingestion; disagreements produce adjudication_required.csv
python -m ripple_audit ingest-reviews \
  --config configs/event_audit.yaml \
  --reviewer-a "$REVIEWER_A_LABELS" \
  --reviewer-b "$REVIEWER_B_LABELS" \
  --reviewer-a-bookkeeping reviewer_A_bookkeeping_completed.csv \
  --reviewer-b-bookkeeping reviewer_B_bookkeeping_completed.csv

# 8. After documented adjudication
python -m ripple_audit ingest-reviews \
  --config configs/event_audit.yaml \
  --reviewer-a "$REVIEWER_A_LABELS" \
  --reviewer-b "$REVIEWER_B_LABELS" \
  --adjudication "$ADJUDICATION_LABELS" \
  --reviewer-a-bookkeeping reviewer_A_bookkeeping_completed.csv \
  --reviewer-b-bookkeeping reviewer_B_bookkeeping_completed.csv

# 9. Consensus tables, audited Figure 3, and manuscript-ready text
python -m ripple_audit summarize --config configs/event_audit.yaml
python -m ripple_audit make-figure3 --config configs/event_audit.yaml
python -m ripple_audit write-manuscript-text --config configs/event_audit.yaml
```

All stage commands accept `--dry-run`. Dry runs validate available inputs and
declare intended products without altering source catalogs. The coordinate
stage must complete successfully before event reconstruction. Figure 3 and
completed results text remain gated on human consensus labels.

## Review boundary

The event is the review unit. The first-pass package contains only a blind ID,
relative times, whole-frame crop context, and raw/time-difference/MAD image
sequences. The separately stored bookkeeping package reveals timestamps,
tracks, model contours, neighboring automated detections, and corrected manual
points. Neither package nor this workflow assigns a human morphology label.
