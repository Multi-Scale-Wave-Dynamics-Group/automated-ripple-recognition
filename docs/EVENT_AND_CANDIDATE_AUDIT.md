# Event reconciliation and automated-only candidate audit

Audit date: 2026-07-21. The working tree was dirty before this work; original
catalogs and legacy outputs are preserved. Corrected products are written to a
new versioned output root configured in `configs/audit.yaml`.

## Source schemas and coordinates

| Source | Schema/convention | Status |
|---|---|---|
| `ripple_locations2003.dat`, `ripple_locations2004.dat` | frame code plus two one-based manual coordinate columns; 725 points, no event IDs | VERIFIED |
| Nakamura `IMAGEDATA0` | mapped manual frames are 408 rows by 426 columns | DIFFERENT_FROM_MANUSCRIPT (not 512 x 512) |
| `softmax2003.pkl`, `softmax2004.pkl` | 41-pixel windows, stride 5; class-1 softmax score grids after inference on `rotate(...,90,reshape=False)` images | VERIFIED_IN_CODE |
| cached score grids | one NPZ score grid per evaluated frame, keyed by frame ID | VERIFIED |
| legacy region CSV | connected regions extracted at 0.90, minimum area 100, eccentricity <=0.95 | DIFFERENT_FROM_MANUSCRIPT |

The canonical convention is zero-based `x=column`, `y=row`, upper-left origin,
with arrays indexed `image[y,x]`. Legacy code contains three incompatible
manual transforms: `(y,width-x)`, `(height-y,width-x)`, and direct plotting of
derived coordinates. Because `reshape=False` is used on non-square arrays, a
generic 90-degree formula also requires center/crop offsets.

The archive convention validated against real score maps and author-identified
overlays is `x_canonical = width - source_y`, `y_canonical = width - source_x`.
Across 725 points, the median model score at the legacy coordinates is 0.280,
whereas it is 0.901 at the corrected one-based coordinates; 19.6% versus
66.6% lie within 10 pixels of a score above 0.90. This evidence validates the
archive convention but does not imply that model agreement defines truth.

The erroneous transform affected legacy plotting, patch reconstruction in
`ripple_rebuttal/patch_manifest.py`, derived manual-event centroids, matching,
and downstream statistics that used `manual_validation.py`; it was not a
plotting-only defect. Original source catalogs are unchanged.

## Quantitative locked definitions

- Score reconstruction: linear interpolation of 41 x 41, stride-5 window
  scores followed by legacy separable interior Hamming smoothing.
- Frame detection: 8-connected pixels with score >0.99, area >=100 pixels,
  eccentricity <=0.95. No authoritative field-of-view mask exists
  (`CANNOT_VERIFY`); this absence is retained in every detection row.
- The manuscript's “8-pixel merge” is not a legacy within-frame rule.
  Within-frame detections are connected components. Eight pixels is locked as
  the maximum last-centroid displacement for temporal continuation.
- Temporal event: nominal two-minute cadence, no missing frame, <=8-pixel
  displacement, globally nearest one-to-one continuation, minimum one frame;
  split/merge conflicts are flagged. Duration is inclusive of one cadence.
- Manual events: the raw source has points only. The same cadence, gap, and
  displacement rule is applied to points. These are derived, not curated,
  durations.
- Event match: same-night events, at least 50% temporal overlap, at least one
  spatially corresponding frame, >=50% of overlapping frames spatially
  corresponding, a 41 x 41 manual support box, and a 20-pixel centroid gate.
  Eligible pairs enter maximum-weight one-to-one bipartite assignment.

These values were locked from code/manuscript wording and the annotation
support size before viewing final archive accounting; they were not tuned to
recover approximately 720/952/650.

## Claim status

| Claim | Status |
|---|---|
| manual catalog has authoritative temporal event IDs | CANNOT_VERIFY / absent in supplied files |
| 512 x 512 archive images | DIFFERENT_FROM_MANUSCRIPT |
| 41 x 41 windows and stride 5 | VERIFIED_IN_CODE |
| calibrated probabilities | DIFFERENT_FROM_MANUSCRIPT; scores are uncalibrated |
| catalog threshold 0.99 | VERIFIED_AS_LOCKED_REANALYSIS; legacy region catalog used 0.90 |
| within-frame 8-pixel merge | NOT_IMPLEMENTED in legacy code |
| authoritative temporal event linker | NOT_IMPLEMENTED in legacy code |
| one-to-one event matcher | implemented by the new audited pipeline |
| approximately 720/952/650 | CANNOT_VERIFY and not used as tuning targets |
| comparable independently curated manual durations | CANNOT_VERIFY |
| final morphology of automated-only candidates | PENDING_HUMAN_REVIEW |

Season assignment is March-May spring, June-August summer,
September-November autumn, and December-February winter. Legacy lifetime code
incorrectly placed all manual points in the first bin; manual durations from
this workflow are explicitly derived under the locked linker.

## Executed primary accounting and review boundary

The coordinate-gated run produced 503 derived manual events and 9,956
automated events. Maximum-weight one-to-one matching selected 150 pairs,
leaving 353 manual-only events and 9,806 automated-only candidates. Manual
catalog recovery is 29.821%, and the automated match fraction is 1.507%.
Changing the spatial gate to 15, 20, or 25 pixels left the selected-pair count
at 150 under the other locked eligibility criteria.

Because 9,806 candidates are impractical for a two-reviewer census, a fixed
seed (731) selected a stratified sample of 240 by season, score quartile,
duration category, and area quartile. Inclusion probabilities are retained.
The run created 240 blinded first-pass PNG/PDF packages, 240 separate
bookkeeping PNG/PDF packages, two differently randomized first-pass forms,
two differently randomized bookkeeping forms, a 25-case pilot manifest, and
an all-sample montage. No morphology or bookkeeping result is reported before
independent human forms and documented adjudication are supplied.

## CLI

```bash
python -m ripple_audit audit --config configs/audit.yaml --dry-run
python -m ripple_audit validate-coordinates --config configs/audit.yaml
python -m ripple_audit build-events --config configs/audit.yaml
python -m ripple_audit match-events --config configs/audit.yaml
python -m ripple_audit build-review-packages --config configs/audit.yaml
python -m ripple_audit generate-review-forms --config configs/audit.yaml
python -m ripple_audit ingest-reviews --config configs/audit.yaml
python -m ripple_audit summarize --config configs/audit.yaml
python -m ripple_audit make-figure3 --config configs/audit.yaml
python -m ripple_audit write-manuscript-text --config configs/audit.yaml
```
