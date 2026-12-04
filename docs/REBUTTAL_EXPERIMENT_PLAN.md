# Rebuttal experiment plan

The pre-change findings are in EXPERIMENT_AUDIT.md. The implementation is
additive: legacy scripts/results remain untouched, while ripple_rebuttal/
provides manifest-driven controls and hash-addressed stage records.

## Locked order

1. Validate paths, timestamps, QC fields, and source provenance.
2. Create repeated 70/15/15 observing-night splits. Event IDs union nights
   before assignment; assert night, event, and content-hash isolation.
3. Run the matched 2 x 2 normalization/architecture grid from scratch.
4. Cache validation and test-night raw window scores independently.
5. Build spatial clusters/events and select matching/post-processing settings
   from validation nights only.
6. Freeze the operating point, then evaluate held-out test nights once.
7. Audit automated-only candidates and train hard-negative variants using
   adjudicated training-night candidates only.
8. Reconstruct comparable lifetimes only where manual sources support it,
   calculate exposure, and investigate seasonal differences cautiously.
9. Only after all choices are locked, combine training and validation nights
   for the final descriptive archive catalog. Preserve held-out outputs.

The initial design has 12 fits (four configurations x three splits). Five
repeats are supported by changing split.repeats.

Without adjudication, the validation operating point is the lowest
automated-only-candidate rate among settings with at least 90% manual-catalog
recovery. This is a documented constraint, not an objective optimum.

The dependency-free controls and synthetic smoke path run now. Real fitting
and archive inference are NOT_RUN: scientific/ML packages and a canonical
source-night/event patch manifest are unavailable. Manual files are frame
points rather than authoritative events.

