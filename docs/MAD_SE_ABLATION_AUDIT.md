# MAD-normalization and SE-architecture ablation audit

Audit date: 2026-07-21. The repository was dirty before this audit; existing
artifacts are preserved and are not silently promoted to publication results.

## Decision summary

The existing 12-run `outputs/reconstructed_ablation` grid is **not** the
requested controlled 2 x 2 experiment. It used leakage-safe repeated grouped
splits and completed four named configurations for three repeats, but two
independent scientific controls fail:

1. its patch builder crops `IMAGEDATA0` directly and records the representation
   as `archive_IMAGEDATA0_provenance_unverified_likely_difference`; it does not
   construct or prove the required common time-difference product;
2. `nets/RippleCNN.py` and `nets/RippleSE.py` are different backbones, not one
   backbone with SE blocks disabled/enabled.

The existing run metrics therefore cannot isolate MAD, SE, or their
interaction and must not be used to answer the reviewer question.

## Data representation and preprocessing order

### Recoverable time-difference code

`diff_by_frame.py`, `td2nc.py`, and `image_processing.py` use
`xarray.DataArray.diff(dim="time")`. The equation is the signed adjacent
increment

`D[i] = R[i + 1] - R[i]`.

No absolute value is applied. Numeric/timedelta coordinates are assigned the
midpoint of the paired times in `diff_by_frame.py`; otherwise the later time is
used. These scripts do not enforce a two-minute tolerance and skip files with
fewer than two time samples. Differencing therefore suppresses stationary or
slowly evolving structure and emphasizes temporal changes; moving structures
may form positive/negative pairs or decorrelate.

### Actual Nakamura classifier path

The recoverable production paths (`classify.py`, `plot_classified.py`,
`ripple_rebuttal/manual_validation.py`) read one two-dimensional
`IMAGEDATA0` array, rotate it +90 degrees with `reshape=False`, apply spatial
MAD normalization, and extract sliding windows. They do **not** subtract a
previous file. NetCDF attributes do not identify `IMAGEDATA0` as raw intensity
or a time-difference product. Values are signed and roughly centered, but
that observation is not provenance. The `2005flat` and non-flat copies of an
examined common file are byte-equivalent array products, so the directory name
also does not establish differencing.

Consequently the exact upstream equation, temporal separation, missing-frame
policy, and valid-pixel domain for the 2003/2004 `IMAGEDATA0` products are
`CANNOT_VERIFY`. A scientifically valid final ablation requires either:

- provenance confirming that these arrays already equal a specified
  time-difference product; or
- the corresponding pre-difference raw frames so one common `D_t` can be
  constructed explicitly.

### Normalization

The repeated legacy MAD equation is

`clip(0.5 * (x - median(x)) / (4 * MAD(x)) + 0.5, 0, 1)`,

which is algebraically identical to

`clip((x - median(x)) / (8 * MAD(x)) + 0.5, 0, 1)`.

`MAD(x) = median(abs(x - median(x)))`. It is computed spatially over the
current array, after the +90-degree rotation in deployment. Legacy code uses
all pixels, has no field-of-view mask, generally uses ordinary rather than
NaN-aware medians, and has no epsilon/zero-MAD handling. The controlled
implementation must use finite valid pixels and a recorded epsilon.

No established conventional comparator exists in the main pipeline. The
earlier reconstructed grid used
`clip((x - mean(x)) / (8 * population_std(x)) + 0.5, 0, 1)` with an epsilon,
but fixed the scale to 8 without matching training-frame clipping fractions.
That grid therefore also does not satisfy the requested training-only scale
selection procedure.

## Architecture comparison

### Existing baseline (`nets/RippleCNN.py`)

- six 2 x 2 convolutions with channels 16, 32, 32, 64, 64, 128;
- batch normalization and ReLU after every convolution;
- 2 x 2 max pooling after the first five convolutions;
- flatten and one two-logit linear classifier;
- 66,866 trainable parameters for 41 x 41 input.

### Existing SE model (`nets/RippleSE.py`)

- initial 3 x 3, 1-to-32 convolution;
- two 32-channel residual blocks, each with two 3 x 3 convolutions and SE;
- 32-to-64 convolution and one 64-channel residual block with SE;
- 64-to-128 convolution;
- three max pools, adaptive global average pooling, dropout 0.3, and a
  two-logit classifier;
- SE reduction ratio 16, applied after residual-block convolution/batch norm
  and before residual addition;
- 205,642 trainable parameters.

The models differ in input channel plan, kernel size, residual topology,
number and placement of convolutions, pooling, feature aggregation, dropout,
classifier geometry, and parameter count. The SE model is not the baseline
plus only SE parameters. The manuscript meanwhile describes six 3 x 3
convolutions with channels 16, 32, 32, 64, 64, 128, stride 1, same padding,
batch normalization/ReLU, and pooling after every two convolutions. Neither
current class matches that description exactly.

A valid new comparison must instantiate one common manuscript-style backbone
and toggle SE gates at documented locations; a test must compare all non-SE
module types and tensor shapes.

## Training and split behavior

Legacy `train.py` uses a patch-level stratified 80/20 train/validation split,
no held-out test set, and stochastic validation rotation. It cannot support
the requested conclusion.

The newer `ripple_rebuttal.splits` implementation does create deterministic
70/15/15 repeated partitions with complete observing nights and event-unioned
night groups. It asserts no night, event ID, or patch hash crosses subsets and
reports class/year/season counts. This control is suitable for reuse after the
input representation is corrected.

The reconstructed patch manifest contains 1,450 rows (725 manual positives and
725 spatially separated but unadjudicated backgrounds) from 60 observing
nights. Background labels are not independent human-confirmed negatives. The
three grouped repeats use seeds 731, 732, and 733. The 12 saved runs report
`COMPLETED`, use Adam (learning rate 0.001, weight decay 0.0001), StepLR
(step 10, gamma 0.5), batch size 64, at most 30 epochs, patience 8, and
validation-loss checkpointing. Their predictions are held-out according to
the new manifest, but the representation and architecture confounds above
invalidate them for the requested causal comparison.

## Full-image deployment and post-processing

- window size 41 and stride 5 are implemented;
- model output is a class-1 two-logit softmax **model score**, not a calibrated
  probability;
- score-map reconstruction in the audited retrospective run uses linear
  interpolation and separable interior Hamming smoothing;
- no authoritative valid field-of-view mask exists;
- legacy score thresholds include 0.80, 0.90, 0.97, and 0.99;
- within-frame processing is connected-component extraction, not a verified
  8-pixel merge;
- an explicit new event audit derives temporal tracks and one-to-one matches,
  but the supplied manual catalog contains frame-level points rather than
  curated manual event IDs.

Threshold selection on validation nights and full held-out test-night
deployment have not been completed for a scientifically controlled 2 x 2
grid.

## Existing figures

Figure 2 generation visualizes legacy baseline/SE training histories, whose
architectures are not controlled. Figure 3 generation overlays source/MAD
images, scores, and catalogs. Neither figure establishes a normalization main
effect or human visibility effect. Existing normalization examples are
technical illustrations, not a randomized blinded crossover study.

## Manuscript-setting verification matrix

| Setting | Status | Evidence |
|---|---|---|
| 512 x 512 images | DIFFERENT_FROM_MANUSCRIPT | Mapped 2003/2004 `IMAGEDATA0` arrays are 408 x 426. |
| two-minute cadence | CANNOT_VERIFY as a strict rule | Filenames are often about two minutes apart but contain gaps and second offsets. |
| signed adjacent differencing | VERIFIED_IN_CODE in standalone scripts | Not proven to create the Nakamura classifier input. |
| production input is time-differenced | CANNOT_VERIFY | Classifier reads `IMAGEDATA0` directly; source attributes are empty. |
| MAD factor 8 | VERIFIED_IN_CODE algebraically | Legacy expression uses 0.5/(4 MAD), equal to 1/(8 MAD). |
| finite valid-pixel mask | NOT_IMPLEMENTED in legacy path | All pixels are used; no authoritative FOV mask supplied. |
| normalization epsilon | NOT_IMPLEMENTED in legacy path | Controlled helper adds epsilon, but production code generally does not. |
| 41 x 41 patches | VERIFIED_IN_CODE | Training resize and inference windows. |
| stride 5 | VERIFIED_IN_CODE | Full-image inference. |
| six filters 16/32/32/64/64/128 | VERIFIED_IN_CODE only for legacy baseline channel counts | SE model has a different residual backbone. |
| 3 x 3 convolutions throughout | DIFFERENT_FROM_MANUSCRIPT | Legacy baseline uses 2 x 2; SE topology differs. |
| baseline and SE differ only by SE blocks | DIFFERENT_FROM_MANUSCRIPT | Many topology and head differences; 66,866 vs 205,642 parameters. |
| 70/15/15 night-grouped split | VERIFIED in newer split code | DIFFERENT_FROM_MANUSCRIPT/legacy saved training; usable for a new run. |
| at least three repeated grouped splits | VERIFIED for reconstructed manifest | Existing models remain confounded. |
| score threshold 0.99 | CANNOT_VERIFY as unique production rule | Multiple legacy thresholds exist. |
| within-frame merge below 8 pixels | NOT_IMPLEMENTED in legacy extraction | Connected components are used. |
| temporal event linking | NOT_IMPLEMENTED authoritatively | New derived linker exists, with explicit limitations. |
| completed blinded visibility study | NOT_IMPLEMENTED | No crossover packages or human responses exist. |

## Gate before final experiments

Final model training and blinded display generation must not start until the
common input representation is resolved. Required author/data input is:

1. identify `IMAGEDATA0` as raw intensity or a precomputed difference and
   provide its exact generating equation; or provide the upstream raw frame
   sequence;
2. approve the manuscript-style common backbone and SE insertion locations;
3. provide/approve a valid-pixel/FOV mask policy;
4. confirm that spatially separated background patches may serve as reference
   negatives, or provide adjudicated negative controls.

Until then, controlled model results, human-visibility conclusions, completed
Results text, and a submit-ready reviewer response are `NOT_RUN` or
`PENDING_HUMAN_REVIEW`, never inferred from the confounded legacy grid.
