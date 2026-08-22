# Frame-detection and temporal-event audit

Audit date: 2026-07-21. This document precedes the revised scientific-output
run. Original catalogs, score maps, and prior outputs are preserved.

## Processing units and source schemas

| Product/source | What one row or cell represents | Count in the prior audited run | Status |
|---|---|---:|---|
| `ripple_locations2003.dat`, `ripple_locations2004.dat` | one manual point in one image | 725 | frame-level annotation; no curated event ID |
| `softmax2003.pkl`, `softmax2004.pkl` and cached NPZ grids | one model score per 41-pixel sliding window location | not an event catalog | patch/window-level output |
| `automated_frame_detections.csv` | one connected thresholded score region in one image | 12,300 | frame-level detection |
| `manual_events.csv` | one track derived by linking manual points | 503 | provisional event, not independently curated |
| `automated_events.csv` | one track derived by linking automated regions | 9,956 | event |
| one-to-one match table | one eligible manual-event/automated-event assignment | 150 | event-level match in the preserved prior run |

A **frame-level detection** is a point or connected region at one timestamp.
An **event** is a track containing one or more spatially related frame-level
detections. Repeated detections in successive frames are event members and are
not independent automated-only candidates.

The prior event-size distributions expose why frame and event counts must not
be interchanged: 362/503 derived manual events and 8,358/9,956 automated events
contain one frame. The remaining events contain multiple frame detections.

## Places where terminology was previously interchangeable

- `analysis/event_matching.py` correctly distinguishes standardized
  detections from summarized events, but calls the distance used to link
  tracks a `merge_distance_pixels`; it is a temporal continuation gate, not a
  within-frame merge.
- `analysis/compute_event_metrics.py` labels its derived tracks provisional;
  other manuscript-oriented scripts consume those tracks as events without
  repeating that limitation.
- `ripple_rebuttal/manual_validation.py` first extracts connected regions per
  frame and then links them, while generic names such as `automated`,
  `manual`, and `ripple` obscure which processing unit is being handled.
- Legacy plotting/statistics scripts use “ripple,” “occurrence,” and
  “detection” for manual point rows, connected automated regions, and linked
  tracks in different contexts. `plot_ripple_hour_distribution.py` treated
  manual frame annotations as if they supplied lifetimes; they do not.
- A score-grid cell is a sliding-window **patch score**, not a frame detection
  and not an event. A thresholded connected score region is a frame detection.

New `ripple_audit` outputs use explicit IDs:
`frame_detection_id`, `manual_annotation_id`, `automated_event_id`, and
`manual_event_id`.

## Images, timestamps, and coordinates

- Mapped Nakamura `IMAGEDATA0` arrays are 408 rows by 426 columns, not
  512 x 512 or 1024 x 1024.
- Filenames encode timestamps as `YYMMDDHHMMSS`; parsed timestamps are stored
  as ISO-8601 values. `observing_night` is the six-digit date code.
- The canonical convention is zero-based `x=column`, increasing left to
  right, and `y=row`, increasing top to bottom, with upper-left origin and
  array indexing `image[y, x]`.
- Manual source values are one-based archive coordinates. The verified archive
  mapping is `x = image_width - source_y` and
  `y = image_width - source_x` for the supplied non-square images.
- Model inference applies `scipy.ndimage.rotate(image, 90, reshape=False)`.
  Because the images are non-square, a generic square-image rotation formula
  is invalid: the retained center crop introduces offsets.
- No 1024-to-512 binning or crop offset is applied to these supplied catalogs.
  The coordinate utility nevertheless tests scaling, crop offsets, reflections,
  axis swaps, non-square images, and invalid coordinates.

All 725 converted manual annotations were in bounds in the prior coordinate
gate. The erroneous legacy transform affected plotting, patch reconstruction,
manual-event centroids, and matching. It was therefore a scientific matching
error, not a plotting-only error. Season assignment depends on timestamps and
was not changed by the coordinate transform.

## Frame-level automated-detection definition

The supplied cached score grids are reconstructed to full-image resolution by
linear interpolation followed by the legacy separable interior Hamming
smoothing. A frame detection is an 8-connected component of reconstructed
score greater than 0.99, with area at least 100 pixels and eccentricity no
greater than 0.95. Sliding-window patch size is 41 pixels and stride is 5
pixels. Fully contained windows are used; interpolation extends endpoint
values at image edges. The supplied repository has no authoritative valid
field-of-view mask, so this is recorded as unavailable rather than silently
assuming every pixel is valid.

There is no implemented legacy “8-pixel within-frame merge.” Eight pixels is
used below as a temporal centroid-displacement gate.

## Temporal event definitions

The supplied manual catalogs contain frame-level points only. Consequently,
manual events are derived, not curated. Manual and automated detections are
linked separately using nominal two-minute cadence, no missing frame, and a
maximum 8-pixel centroid displacement. At each timestamp, candidate
continuations are assigned globally from smallest distance with at most one
detection per track and one track per detection. Competing continuations are
flagged as possible split/merge cases. The minimum event length is one frame;
inclusive duration is `(last_timestamp - first_timestamp) + 2 minutes`.

This rule is transparent and reproducible but is not an independently
validated physical-event definition. Any manuscript result using the derived
manual events must state this limitation.

## Event matching and prior 150-match result

The preserved prior run formed 1,246 same-night, temporally proximate candidate
pairs. Of these, 208 passed its temporal/spatial eligibility rules. Maximum-
weight one-to-one bipartite assignment retained 150 pairs; 58 otherwise
eligible pair rows lost a one-to-one conflict. The resulting preserved
accounting was M=503, A=9,956, K=150, manual-only=353, and automated-only=9,806.

The low match count is therefore not obtained by subtracting frame rows. It
arises after temporal linking, pair eligibility, and one-to-one conflict
resolution. Most rejected temporally proximate pairs had no spatially
corresponding frame: 952/1,246 had zero spatial-match frames under that run.

The prior implementation counted a frame as spatially corresponding when
either centroid distance was within the configured gate **or** the 41 x 41
manual support box had any bounding-box intersection with the automated
region. This Boolean OR can make 15/20/25-pixel centroid sensitivity gates
redundant for overlapping support boxes, explaining why all three reported
150 matches. That sensitivity result must not be interpreted as evidence that
matching is generally insensitive to spatial tolerance. The revised run will
expose the centroid and optional-overlap requirements separately and record
the exact active rule.

## Season and local time

Calendar seasons are March-May (spring), June-August (summer),
September-November (autumn), and December-February (winter). Event season and
observing night are assigned from event start time. Local civil-time conversion
is not part of event reconciliation and is therefore `NOT_IMPLEMENTED` in this
workflow; existing local-time manuscript outputs require a separate timezone
and daylight-saving audit.

## Claim status before the revised run

| Claim | Status |
|---|---|
| manual input contains curated temporal events | CANNOT_VERIFY / IDs absent |
| manual rows are frame-level point annotations | VERIFIED |
| automated connected-region rows are frame-level detections | VERIFIED |
| 408 x 426 mapped image dimensions | VERIFIED |
| canonical coordinate transform and bounds | VERIFIED |
| coordinate defect was plotting-only | DIFFERENT_FROM_MANUSCRIPT/assumption; matching was affected |
| 41-pixel windows, stride 5 | VERIFIED_IN_CODE |
| 0.99 primary detection threshold | VERIFIED_AS_LOCKED_REANALYSIS; a legacy CSV used 0.90 |
| 8-pixel within-frame merge | NOT_IMPLEMENTED |
| curated manual durations | CANNOT_VERIFY |
| one-to-one event assignment | VERIFIED in `ripple_audit` |
| prior 15/20/25-pixel robustness claim | DIFFERENT_FROM_INTENDED_TEST; support-box OR rule confounded it |
| morphology of automated-only events | PENDING_HUMAN_REVIEW |

No human morphology or bookkeeping label is inferred from score, duration,
contrast, proximity, or automated flags.
