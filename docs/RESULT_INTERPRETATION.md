# Result interpretation

The retrospective manual-catalog workflow completed on all 60 manual-study
nights (10,864 images), but it is not a held-out rebuttal experiment. It uses
an existing checkpoint with unknown split/training provenance and a legacy
0.90 extraction threshold. Its results may be reported only as catalog
agreement under those explicit settings, not as detector accuracy or
generalization performance. The machine-readable results and limitations are
in `outputs/manual_validation/results/`.

The run produced 725 manual frame detections and 30,048 automated frame
detections. Common linking produced 503 manual events and 25,587 automated
events, with 38 one-to-one matches (manual-catalog recovery 0.07555 and
automated match fraction 0.001485). These unexpectedly low agreement values
must not be interpreted as false-positive rates: unmatched detections are
automated-only candidates, no independent adjudication exists, the manual
catalog is not assumed exhaustive, and the manuscript threshold is unresolved.
Synthetic fixture outputs remain software checks and must not be quoted as
scientific results.

Use model score, not probability, unless held-out calibration is adequate.
Use automated-only candidate, not false positive, until independently
adjudicated.

Manual-catalog recovery equals matched manual events divided by all manual
events. Automated match fraction equals matched automated events divided by
all automated events. Neither is accuracy.

Absence from the manual catalog is not proof of a non-ripple. Morphological
ripple-like detection is separate from physical instability interpretation.
An autumn raw excess cannot support a physical explanation: check exposure,
training representation, image/MAD statistics, artifacts/clouds, scores,
durations, year/night outliers, and adjudication. Report raw counts and rates.

Compare lifetimes only after applying one documented definition to both
sources. Suppress the direct comparison if manual data cannot support it.
The final archive catalog is descriptive and does not replace held-out tests.
