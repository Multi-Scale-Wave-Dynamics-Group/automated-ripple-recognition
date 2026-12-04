# Blinded human-visibility crossover protocol

The unit of assessment is one held-out case. Each reviewer sees every case
twice in two separated sessions: once with a conventional mean/standard-
deviation rendering and once with the MAD rendering of the exact same
time-difference arrays and crops. Session 1 is counterbalanced within reference
class; Session 2 uses the opposite condition and a new blind ID. Session order
is independently randomized for each reviewer.

Reviewers must judge visible morphology only. Do not infer or guess how an
image was processed. Package filenames and panels contain no normalization
name, reference class, model score, contour, model detection, manual
annotation, season, event status, or case ID. Relative frame times are shown.
The grayscale map, crop, dimensions, interpolation, and contextual frames are
identical between conditions. No additional per-image contrast adjustment is
applied after the locked normalization.

For every blind ID, record:

- `ripple_like_present`: `yes`, `no`, or `uncertain`;
- `confidence`: integer 1 (lowest) through 5 (highest);
- `band_visibility`: integer 1 (lowest) through 5 (highest);
- `at_least_two_coherent_bands`: `yes`, `no`, or `uncertain`;
- `temporal_coherence`: `yes`, `no`, or `uncertain`;
- `artifact_suspected`: `yes`, `no`, or `uncertain`;
- free-text comments if useful.

Reviewers work independently and do not consult the private randomization key.
Use a washout interval of at least seven days between sessions and record each
actual session date. Do not discuss cases between sessions. Responses are
joined to the private condition/reference key only during analysis.

Primary positive-case analysis counts only `yes` as detected; `uncertain` is
not detected. Prespecified sensitivity analyses exclude uncertain responses
and, separately as exploratory, weight them 0.5. Negative-case `yes` responses
define false positives. Binary condition contrasts use paired exact McNemar
tests and paired risk differences; ordinal outcomes use paired Wilcoxon tests.
