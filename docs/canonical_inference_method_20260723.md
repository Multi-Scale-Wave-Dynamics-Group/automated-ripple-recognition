# Adopted RRP inference method

**Configuration ID:** `canonical_timediff_mad_r100clip_threshold095_20260723`  
**Status:** author-selected operational method  
**Date adopted:** 2026-07-23

## Summary

The adopted inference method uses explicit two-minute time differences, full-frame MAD normalization, the saved RippleSE checkpoint, a score threshold of 0.95, and a radius-100 central pixel-domain ROI. Threshold components that pass the locked area and eccentricity tests are clipped at the radius boundary instead of being discarded when they cross it.

This replaces complete-component radius rejection as the operational inference rule. Earlier threshold-0.95 and threshold-0.99 complete-rejection outputs remain available as sensitivity/provenance packages and must not be silently overwritten.

## Scope and provenance

This document specifies the algorithm that generated the canonical deployment
product. The deployed model is `RippleSEModel(num_classes=2)` loaded from
`previous_weight/best_model_RippleSEModel.pth` (SHA-256
`eadd1eea9e2859c02c98804ed668d5590d5f0ecc33e44ca64958e97da6f24b50`).
Class index 0 is the non-ripple class and class index 1 is the ripple class.

The network architecture and deployment operations below are directly
recoverable from the source code and run manifest. The historical training
script and saved run configurations also preserve a training recipe, but the
deployed checkpoint hash does not match either preserved March 2026 training-
run checkpoint. Consequently, the training settings are reported as the
repository-recorded historical methodology, not as cryptographically verified
lineage for the deployed weights.

## Data and preprocessing

### Deployment input

The source data are the archived `IMAGEDATA0` arrays. For each target time
\(t\), the algorithm looks up the immediately preceding image within the same
observing night. The pair is accepted only when its separation is 118.5--121.5
seconds. A frame without an acceptable predecessor is marked unavailable; it
is not differenced across a longer gap.

The signed temporal difference is calculated on the unrotated arrays:

\[
D_t = \mathrm{IMAGEDATA0}_t-\mathrm{IMAGEDATA0}_{t-1}.
\]

The result is then rotated by 90 degrees with `reshape=False`, consistently
with the manual-coordinate display. Full-frame median-absolute-deviation (MAD)
normalization is

\[
m=\operatorname{median}(D_t),\qquad
\operatorname{MAD}=\operatorname{median}(|D_t-m|),
\]

\[
x_{\mathrm{norm}} =
\mathrm{clip}\left(0.5\frac{D_t-m}{4\,\operatorname{MAD}}+0.5,0,1\right).
\]

A nonpositive or nonfinite MAD is treated as an invalid normalization rather
than divided through. To reproduce the legacy numerical path, the normalized
array is multiplied by 255, converted to unsigned 8-bit integers, converted
back to floating point, and divided by 255 before entering the CNN.

### Sliding-window sampling

The normalized single-channel image is sampled with \(41\times41\)-pixel
windows at a five-pixel stride. Every accepted model window must be supported
entirely by the rotated source array. The admissible domain also includes the
legacy inspection crop (`x=26..401`, `y=25..380` for the 408 by 426 display).
These requirements prevent inference from using rotation padding or the
interpolated score-map edge.

The manual \(41\times41\) support used for validation is a separate construct:
it is a square extending 20 pixels in each direction from a corrected manual
annotation center. It is an annotation support and matching tolerance, not a
segmentation mask and not an additional input channel.

## Network architecture

`RippleSEModel` is a residual squeeze-and-excitation CNN with 205,642 trainable
parameters. All convolutions use stride 1 and same-size padding unless stated
otherwise.

| Stage | Operation | Output for one \(41\times41\) patch |
|---|---|---:|
| Input | One grayscale channel | \(1\times41\times41\) |
| Stem | \(3\times3\) convolution, 1 to 32 channels; batch normalization; ReLU | \(32\times41\times41\) |
| Stage 1 | Two 32-channel residual SE blocks; \(2\times2\) max pooling | \(32\times20\times20\) |
| Stage 2 | \(3\times3\) convolution, 32 to 64 channels; batch normalization; ReLU; one 64-channel residual SE block; \(2\times2\) max pooling | \(64\times10\times10\) |
| Stage 3 | \(3\times3\) convolution, 64 to 128 channels; batch normalization; ReLU; \(2\times2\) max pooling | \(128\times5\times5\) |
| Head | Adaptive global average pooling; dropout \(p=0.3\); fully connected layer | Two logits |

Each residual SE block applies

1. a \(3\times3\) convolution, batch normalization, and ReLU;
2. a second \(3\times3\) convolution and batch normalization;
3. channel-wise SE recalibration;
4. addition of the identity input followed by ReLU.

For SE recalibration, global average pooling produces one value per channel.
Two fully connected layers reduce the channel dimension by a factor of 16 and
then restore it. ReLU is used after reduction and sigmoid after expansion; the
resulting channel weights multiply the residual feature maps. No softmax is
part of the network itself. During inference, softmax is applied to the two
output logits and class index 1 is retained as the ripple score.

## Repository-recorded historical training methodology

The historical `train.py` recipe associated with this model family records the
following settings:

| Item | Recorded setting |
|---|---|
| Prepared patch data | 973 grayscale patches: 526 ripple and 447 non-ripple |
| Split | Seed-42 class-stratified 80% training / 20% validation |
| Approximate split counts | 779 training patches; 194 validation patches (105 ripple, 89 non-ripple) |
| Input transform | Grayscale, resize to \(41\times41\), random rotation up to 180 degrees, conversion to a [0,1] tensor |
| Loss | Two-class cross-entropy loss |
| Optimizer | Adam |
| Initial learning rate | \(10^{-3}\) |
| Weight decay | \(10^{-4}\) |
| Batch size | 64 |
| Maximum epochs | 30 |
| Learning-rate schedule | StepLR: multiply by 0.5 every 10 epochs |
| Model selection | Minimum validation loss |
| Early stopping | Stop after 8 epochs without validation-loss improvement |
| Mixed precision | Enabled when CUDA is available |
| Reproducibility | Seed 42; deterministic GPU execution disabled |

The historical code uses one transform object for both training and validation,
so random rotation is also applied to validation samples. The prepared patch
directory does not retain source frame, observing night, physical event, or
adjacent-frame provenance, and the training transform itself does not construct
the explicit signed time differences used by the canonical deployment
pipeline. There is also no independently identified test split for the
deployed checkpoint. These facts limit training/deployment comparability and
prevent the reconstructed patch metrics from being described as independent
test performance.

The later observing-night-grouped 12-run architecture/normalization ablation is
a separate controlled experiment. Its checkpoints are not the checkpoint used
by this canonical inference product and its training results must not be
presented as the deployed checkpoint's training history.

## Canonical inference and post-processing sequence

1. Read `IMAGEDATA0` for the current and immediately preceding archive frames.
2. Accept the pair only when the cadence is between 118.5 and 121.5 seconds. Otherwise mark inference unavailable.
3. Before rotation, calculate the signed difference:

   \[
   D_t = \mathrm{IMAGEDATA0}_t-\mathrm{IMAGEDATA0}_{t-1}.
   \]

4. Rotate the difference consistently with the manual-coordinate display.
5. Apply full-frame MAD normalization:

   \[
   x_{\mathrm{norm}} =
   \mathrm{clip}\left(0.5\frac{x-\mathrm{median}(x)}{4\,\mathrm{MAD}(x)}+0.5,0,1\right).
   \]

6. Preserve the legacy uint8 conversion, then scale to [0,1] for the CNN.
7. Evaluate 41 by 41 patches at a five-pixel stride with `RippleSEModel`; use softmax class index 1 as the ripple score.
8. Linearly interpolate the window-center scores over the full image. Apply separable horizontal and vertical Hamming smoothing with an 11-sample normalized kernel, replacing only positions where a full kernel is available.
9. Define positive pixels using the strict rule `smoothed score > 0.95`.
10. Form eight-connected components.
11. Reject a component if its original area is less than 100 pixels or its original eccentricity exceeds 0.95.
12. Reject the complete component if any pixel lies outside the admissible model support or if the component touches its edge.
13. Clip each surviving component to the circle centered at (212.5, 203.5) with radius 100 pixels. Do not reject the component merely because it crossed this circular boundary.
14. Discard a component if clipping leaves no pixels. Otherwise recompute its bounding box, score-weighted centroid, area, maximum score, and mean score from the clipped mask while preserving pre-clipping area and eccentricity in the detection catalog.

The ROI is an image-plane pixel-domain central region. It must not be described as a calibrated zenith-angle or geographic mask.

## Validation matching and reported endpoints

A manual annotation is eligible only when its complete rounded-center
\(41\times41\) support lies within the radius-100 ROI and the frame has valid
inference. A model component and manual support correspond when their pixel
masks overlap in the same frame.

Frame recovery credits a frame when at least one eligible model component
overlaps at least one eligible manual support. Object recall uses a maximum-
cardinality one-to-one assignment, so one broad model component cannot be
credited to multiple manual annotations. Unmatched manual supports are false
negatives. Unmatched model components are unadjudicated candidates, not
confirmed false positives.

## Why radius clipping was adopted

The locked one-rule-at-a-time sensitivity analysis kept the CNN scores and all other rules fixed:

| Rule | Frame recovery | One-to-one object recall | Retained components | Unmatched candidates |
|---|---:|---:|---:|---:|
| Complete radius rejection | 198/336 (58.9%) | 203/407 (49.9%) | 382 | 179 |
| Radius clipping | 255/336 (75.9%) | 263/407 (64.6%) | 671 | 408 |

Radius clipping recovered 57 additional manual-positive frames and 60 additional one-to-one manual objects without losing any baseline match. Disabling the minimum-area filter recovered only three frames, disabling eccentricity recovered none, and image-support clipping had no effect inside the radius-100 ROI.

Radius clipping also increased unmatched candidates by 229. Those regions are unadjudicated and are not confirmed false positives.

## Current validation result

For the radius-100 manual cohort at threshold 0.95:

- Manual-positive frames in ROI: 358
- Evaluable frames: 336
- Unavailable frames: 22
- Frame spatial true positives: 255
- Frame spatial false negatives: 81
- Frame recovery: 75.9% (Wilson 95% interval 71.0% to 80.2%)
- Eligible manual objects: 407
- One-to-one true-positive pairs: 263
- False-negative manual objects: 144
- Object recall: 64.6% (Wilson 95% interval 59.9% to 69.1%)
- Eligible clipped model components: 671
- Unmatched model candidates requiring adjudication: 408

Specificity and false-positive rate are unavailable because this cohort contains no independently confirmed negative frames.

## Reproduction

Submit:

```bash
qsub timediff_contour_inference_r100clip.pbs
```

The executable settings are also recorded in `configs/canonical_inference_r100clip_threshold095.json`. The generated run manifest records the checkpoint hash, cached-score specification, preprocessing, ROI rule, and output paths.

Primary implementation sources are `nets/RippleSE.py` for the architecture,
`train.py` and `runs/RippleSE_*/config.json` for the historical training
recipe, `ripple_rebuttal/manual_validation.py` for normalization, window
scoring, interpolation, and Hamming smoothing, and
`scripts/infer_timediff_contours.py` for cadence control, component filtering,
ROI clipping, and detection-catalog generation.

## Scientific limitation

This method was selected using the same manual-positive cohort on which the recovery values above were calculated. It is therefore an adopted operational method, not an independently validated optimum. Freeze this configuration before applying it to independent observing nights. Adjudicate model-only candidates and include manually negative frames before reporting precision, specificity, false-positive rate, or unbiased test performance.
