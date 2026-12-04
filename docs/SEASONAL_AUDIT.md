# Seasonal discrepancy and autumn-bias audit

Status: **PROVISIONAL_EVENT_DEFINITION — DO NOT SUBMIT AS FINAL**

The seasonal audit is implemented in `ripple_audit.seasonal`. It consumes the
coordinate-validated frame catalogs, provisional event catalogs, and fixed
one-to-one match table under `outputs/frame_event_audit_20260721_v1`.

Seasons are fixed as spring (March–May), summer (June–August), autumn
(September–November), and winter (December–February).

## Important exposure limitation

The current `image_manifest.csv` was constructed by
`image_manifest_for_manual_nights`; it includes only nights represented in the
manual point catalog. The audit enumerates every calendar date in the study
interval and distinguishes 60 evaluated usable dates, 265 archive dates that
were available but not evaluated, and 140 dates absent from the archive. It
does not assign zero events to either unevaluated or missing dates.

Consequently, current rates are per 100 hours on the **evaluated,
manual-catalog-selected nights**, not full-archive exposure-normalized rates.
The equality of manual-active, automated-active, and shared-active days in this
cohort is selection-conditioned and cannot establish a same-active-day cause.
A complete archive inference run is required to remove this limitation.

## Counting units

- Manual source rows: frame-level point annotations.
- Automated frame rows: connected image regions derived from thresholded score
  maps.
- Manual and automated events: temporal linkages of their respective frame
  detections.
- Automated-only rows: candidate events remaining after one-to-one event
  matching. They are not automatically false positives.

The current event linker uses 2-minute cadence, zero allowed missing frames,
and an 8-pixel continuation gate. These are sensitivity settings rather than a
verified legacy event definition. Human morphology and bookkeeping review
forms are unfilled, so candidate-audit tables are marked
`PENDING_HUMAN_REVIEW`.

## Commands

Dry run:

```bash
python -m ripple_audit.seasonal \
  --input-root outputs/frame_event_audit_20260721_v1 \
  --raw-root Nakamura_imager \
  --output outputs/seasonal_audit --dry-run
```

Execute locally:

```bash
source /glade/campaign/univ/uerf0005/.venv/bin/activate
python -m ripple_audit.seasonal \
  --input-root outputs/frame_event_audit_20260721_v1 \
  --raw-root Nakamura_imager \
  --output outputs/seasonal_audit \
  --split-manifest outputs/reconstructed_ablation_corrected/manifests/night_splits_9814fc39f293.csv \
  --deployment-root outputs/reconstructed_ablation_corrected/deployment_validation \
  --seed 731
```

PBS execution is provided by `seasonal_audit.pbs`. The cached-score validation
sweep is provided by `reconstructed_postprocess_sweep.pbs`; its distance factor
is a temporal continuation centroid gate, not a within-frame region merge
distance. The latter remains a separately documented `NOT_RUN` requirement.
