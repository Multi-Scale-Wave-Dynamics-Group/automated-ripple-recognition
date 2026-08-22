# Automated Ripple Recognition: pre-change experiment audit

Audit date: 2026-07-21  
Audited commit: `21c812fd997230a9e578cf9b7359c309f5517991` (dirty working tree)  
Scope: source code, local file inventories, saved run configurations/logs, and
machine-readable derived catalogs. Existing derived metrics are inventoried,
not accepted as scientifically valid without provenance.

## Post-audit data verification (2026-07-21)

Using `/glade/work/jiahuih/conda-envs/RRP_env/bin/python`, all 725 rows in
`ripple_locations2003.dat` and `ripple_locations2004.dat` mapped uniquely to
archive images. They cover 469 frames and 60 archive date directories. The
mapped images have data dimensions 408 x 426, not 512 x 512. The prepared
study-date manifest contains 10,864 images; none failed NetCDF loading during
the GPU inference run. Therefore the 512 x 512 manuscript claim is
**DIFFERENT_FROM_MANUSCRIPT** for this manual-validation source archive.

The manual files contain 725 point detections, not 725 event identities. A
common deterministic linker (2-minute nominal cadence, no missing frame,
8-pixel centroid gate, inclusive duration) derives 503 manual events. This is
an analysis definition, not recovery of an authoritative legacy event catalog.

## Executive findings

The current repository does **not** implement the manuscript's claimed
70/15/15 image-grouped train/validation/test protocol. The current `train.py`
uses a seeded, class-stratified **patch-level 80/20 train/validation split**, has
no test split, and applies random rotation to validation samples. Patch names
in `rippleData` do not retain a timestamp, source image, night, or event ID, so
night/event leakage in the saved runs cannot be ruled out. The archived run
configurations explicitly record this 80/20 protocol.

The classifier produces two logits and is trained with cross-entropy. Full
image inference applies a two-class softmax and stores class-1 scores. It does
not implement a one-output sigmoid model, and the scores have not been
calibrated. The scientifically correct current term is **model score**.

The MAD equation, 41-pixel window, and 5-pixel stride occur in deployment
code, but thresholds and connected-component filters differ among scripts.
There is no implemented field-of-view mask. Legacy catalog matching is
same-image point matching, whereas the new `analysis/event_matching.py` linker
is explicitly provisional and does not reproduce the manuscript counts.
Manual source files are frame-level points, not authoritative event catalogs.

Although large local image archives and patch folders exist, the default
Python environment lacks NumPy, pandas, PyTorch, torchvision, scikit-learn,
SciPy, scikit-image, xarray, netCDF4, matplotlib, Pillow, and pytest. Model
training, NetCDF validation, and archive inference are therefore unavailable
in the default environment until an appropriate software environment is
supplied. A separate inactive project virtual environment has NumPy/pandas and
basic plotting/image packages but still lacks PyTorch, xarray/netCDF4, and the
other required scientific dependencies.

## Repository structure and local material

- `train.py`: current monolithic training entry point.
- `classify.py`, `classify_new.py`: monolithic full-image sliding-window
  inference scripts with hard-coded absolute paths and years.
- `nets/RippleCNN.py`: six-convolution vanilla CNN.
- `nets/RippleSE.py`: residual SE-CNN.
- `nets/RippleAdvanced.py`: additional CBAM/FPN model, outside the requested
  two-architecture ablation.
- `diff_by_frame.py`, `image_processing.py`, `td2nc.py`: time differencing and
  image export scripts with hard-coded paths.
- `plot_classified.py`, `plot_classified_new.py`: score-map interpolation,
  Hamming smoothing, thresholding, and connected-component visualization.
- `analyze_ripple_statistics.py`: legacy region extraction and same-file
  manual/automated matching.
- `analysis/`: recent revision analyses; event definitions and results in this
  folder correctly describe themselves as provisional in several places.
- `rippleData/`: 973 files (526 `ripple`, 447 `none`, including one `.DS_Store`);
  sampled images are 41 x 41 JPEGs. Names such as `2003_00001.jpg` do not
  encode source frame/night/event provenance.
- `cropped_ripples_mm_norm/`: 730 ripple and 432 non-ripple PNG patches plus a
  coordinate file. Names encode date/time index/location/rotation more often
  than `rippleData`, but no canonical manifest exists.
- `syntheticRippleData/`: 1,000 files per class plus eight root-level generated
  examples; not used by the saved default configurations.
- `Nakamura_imager/`: 103,427 NetCDF files found; filenames generally encode
  timestamps. File content could not be inspected without xarray/netCDF4.
- `ALOASI_imager/`: 10,301 NetCDF files found, including raw and derived
  difference files.
- `ripple_locations2003.dat`, `ripple_locations2004.dat`: raw frame-level
  manual point annotations. Nonblank-row parsing found 410 and 315 points,
  respectively, covering 26 and 34 dates. They do not contain event IDs,
  start/end times, masks, or adjudication.
- `softmax*.pkl`, `ripple_stats*/`, `revision_outputs/`: legacy/derived scores
  and catalogs. These are retained but lack a complete immutable run manifest.
- `runs/*/config.json`: saved training configurations; all inspected configs
  use seed 42, 41-pixel images, batch size 64, 80/20 patch split, Adam,
  StepLR, 30 epochs, and validation-loss checkpointing.

The working tree was already dirty before this audit. In particular,
`README.md`, `train.py`, `classify.py`, and `plot_classified.py` had user
changes, and most data/results/scripts were untracked. Those files must not be
treated as a clean historical release.

## Training behavior

### Entry point, data, and split

`train.py::main` constructs one `torchvision.datasets.ImageFolder` from
`rippleData` by default and trains `AdvancedRippleNet`, `RippleSEModel`, and
`RippleCNN` sequentially. `stratified_train_val_split` shuffles individual
patch indices within class using NumPy seed 42 and creates an 80/20 split
(`val_fraction=0.2`). There is no held-out test set, night grouping, event
grouping, duplicate hashing, year/season balancing, or persisted split
manifest. The fallback `random_split` is also patch-level.

Both training and validation subsets reference the same transform:
grayscale, resize to 41 x 41, random rotation uniformly configured over 180
degrees, and tensor conversion. Consequently validation inputs change
stochastically between epochs. Loader generators/workers are not separately
seeded. `deterministic=False` enables cuDNN benchmark mode by default.

### Optimizer, schedule, stopping, and checkpoints

- Loss: `torch.nn.CrossEntropyLoss` on two logits.
- Optimizer: Adam, learning rate `1e-3`, weight decay `1e-4`.
- Scheduler: StepLR, step size 10 epochs, gamma 0.5; stepped after validation.
- Batch size: 64; epoch limit: 30.
- AMP: enabled only on CUDA.
- Early stopping: validation-loss improvement by default, patience 8.
- Checkpoints: `last` every epoch and `best` when validation loss improves;
  model, optimizer, scheduler, scaler, epoch, best score, and config are saved.
- Logs: per-epoch weighted accuracy/precision/recall/F1 and macro validation
  metrics. No sample-level scores, PR/ROC AUC, specificity, calibration,
  training environment, git state, split manifest, or inference timing.
- Resume defect: run directories contain a current timestamp, so a fresh
  invocation normally creates a new directory and cannot discover a previous
  `last` checkpoint automatically.

### Models and exact SE placement

`RippleCNN` has six 2 x 2 convolutions with batch normalization/ReLU, five
2-fold max pools, and one linear two-class head.

`RippleSEModel` starts with a 3 x 3 convolution (32 channels), then:

1. `layer1`: two 32-channel residual blocks, each with an SE block, then pool;
2. `layer2`: 32-to-64 convolution, one 64-channel residual block with an SE
   block, then pool;
3. `layer3`: 64-to-128 convolution and pool; no SE block;
4. global average pool, dropout 0.3, and a two-logit linear head.

Inside each residual block the SE transform is applied **after the second
convolution and batch normalization, before residual addition and final
ReLU**. The SE block globally averages spatial dimensions, uses two linear
layers with reduction 16, ReLU then sigmoid channel gates, and multiplies the
feature tensor. These internal sigmoid gates are not class probabilities.

## Preprocessing and patch deployment behavior

### Time differencing

`diff_by_frame.py`, `image_processing.py`, and `td2nc.py` use
`xarray.DataArray.diff(dim="time")`, i.e. the **signed forward increment**
`frame[t+1] - frame[t]`; no absolute value is taken. `diff_by_frame.py` assigns
the midpoint of adjacent coordinates for numeric/timedelta time, otherwise the
later frame time. The separation is one adjacent frame, not a verified fixed
duration. Filename sequences are consistent with an often two-minute cadence,
but actual time coordinates and gaps were not validated in this environment.

### MAD normalization

The repeated deployment equation is

`clip(0.5 * (x - median(x)) / (4 * MAD(x)) + 0.5, 0, 1)`, where
`MAD(x) = median(abs(x - median(x)))`.

It is spatial over the currently supplied frame/patch array and, in the
time-difference workflow, is applied after differencing. Most scripts use
ordinary median (not NaN-aware), do not restrict statistics to a field-of-view
mask, supply no epsilon, and do not handle zero or near-zero MAD. NaN/invalid
behavior is inconsistent: `diff_by_frame.py` skips all-NaN frames but computes
ordinary medians otherwise; `image_denoising.py` alone uses `nanmedian` and
adds `1e-6`, but it is not the training/deployment path. There is no established
conventional normalization baseline in the core pipeline.

Training does not normalize source pixels explicitly beyond `ToTensor()`;
therefore normalization depends on how the patch files were produced. The
saved configs point to `rippleData`, whose filenames/configs do not prove that
all files use the audited MAD equation.

### Window extraction, masking, and scores

Deployment uses 41 x 41 windows, stride 5 on both axes, and only windows fully
inside the array: `(dimension - 41) // 5 + 1`. It rotates full frames 90
degrees, normalizes, converts each patch to uint8/PIL, and applies grayscale,
resize, and tensor conversion. It processes one window per model call rather
than batching.

There is no field-of-view validity mask and no invalid-window rejection. The
yellow frame drawn by plotting scripts is a visualization inset, not a mask.
The model emits two logits; `softmax(logits, dim=1)[1]` is stored. The variables
named `probability`/`softmax` are uncalibrated model scores.

## Post-processing, matching, lifetime, and seasons

- `plot_classified.py` interpolates the window grid to the frame grid and
  applies separable Hamming smoothing. It visualizes score contours at 0.5,
  0.8, and 0.99; regions above 0.8 are filtered by area >250 and eccentricity
  <0.95; tracer peaks use 0.99. This is connected-component segmentation, not
  an 8-pixel centroid merge.
- `analyze_ripple_statistics.py` uses score threshold 0.90, minimum area 100,
  maximum eccentricity 0.95, and same-file point assignment. Its legacy match
  distance is configured as 20 pixels (a separate function default of 50 is
  overridden). It labels unmatched automated regions as false positives,
  contrary to the required “automated-only candidate” terminology.
- `classify.py` and `classify_new.py` contain 0.97 variables, though the score
  is cached before thresholding and that variable does not define the saved
  score maps. `analysis/revision_config.yaml` declares 0.99 as the manuscript
  catalog threshold and explicitly notes that derived catalogs appear to use
  0.90. Thus no single legacy catalog threshold is verified.
- No authoritative legacy temporal event association was found. Plotting code
  stores per-frame peak lists. `analysis/event_matching.py` recently adds a
  provisional nearest-track linker: one detection per timestamp, 2-minute
  assumed cadence, one-frame maximum gap, and 8-pixel last-centroid distance.
- The provisional manual/model event matcher constructs candidate pairs by
  temporal overlap (zero unresolved tolerance) and mean-centroid distance <=20
  pixels, then uses Hungarian one-to-one minimum-cost assignment. It does not
  yet record every rejected pair/reason, minimum overlapping frames, track
  crossings, fragmentation, or merging diagnostics.
- Provisional lifetime is `(last timestamp - first timestamp) + 2 minutes`, an
  inclusive cadence convention. Manual annotations lack authoritative event
  identities and start/end times, so common manual/automated lifetime
  comparison cannot currently be verified.
- The configurable revision mapping is spring=Mar-May, summer=Jun-Aug,
  autumn=Sep-Nov, winter=Dec-Feb. Older scripts also embed season logic. The
  mapping was not part of training run manifests.
- Usable-observation time, excluded frames/reasons, instrument downtime, and
  exposure-normalized rates are not implemented in the legacy pipeline.

## Existing random seeds and tests

Current saved training configurations use seed 42 for Python, NumPy, and
PyTorch. Deterministic kernels are disabled. No seed is stored for legacy
classification/post-processing and no immutable data manifest exists.

No repository test suite or test configuration was found. The pre-change
command `pytest -q` returned exit 127 because pytest is not installed; no tests
were collected. The analysis scripts contain no unit tests for matching or
event linking.

## Manuscript-claim verification matrix

| Claim | Status | Evidence / discrepancy |
|---|---|---|
| 512 x 512 all-sky images | DIFFERENT_FROM_MANUSCRIPT | The 725 mapped manual annotations refer to 408 x 426 NetCDF arrays; code accepts arbitrary `my, mx`. |
| 2-minute cadence | CANNOT_VERIFY | Revision config assumes 2 minutes and filenames often differ by 2 minutes; actual coordinates/gaps not audited. |
| Time-difference preprocessing | VERIFIED_IN_CODE | Adjacent signed `DataArray.diff(time)` exists. Training patches lack provenance proving all were produced this way. |
| MAD normalization | VERIFIED_IN_CODE | Equation appears repeatedly in inference/export scripts; saved training patches do not prove preprocessing provenance. |
| 41 x 41 patches | VERIFIED_IN_CODE | Training resize and inference windows are 41; sampled `rippleData` JPEGs are 41 x 41. |
| Approximately 1,500/1,500 patches | DIFFERENT_FROM_MANUSCRIPT | Default `rippleData` contains 526 ripple and 446 image-like non-ripple files (plus `.DS_Store`); other folders have different counts and are not used by saved defaults. |
| Vanilla CNN and SE-CNN | VERIFIED_IN_CODE | Both models are defined and saved run logs/configs exist; an advanced model is also trained by default. |
| 70/15/15 train/validation/test | DIFFERENT_FROM_MANUSCRIPT | Current/saved code is patch-level 80/20 train/validation with no test. |
| Same-image patches grouped | DIFFERENT_FROM_MANUSCRIPT | Individual patch indices are stratified; source-image IDs are absent from the default patch names. |
| No observing-night leakage | NOT_IMPLEMENTED | No night/event grouping or leakage assertions. |
| Sliding stride 5 pixels | VERIFIED_IN_CODE | `sx=sy=5` in legacy inference and cached map metadata fields. |
| Score threshold 0.99 | CANNOT_VERIFY | 0.99 is a plot/tracer/config value; extraction code also uses 0.90, 0.97, and 0.8. |
| Spatial merge about 8 pixels | CANNOT_VERIFY | Present only in the recent provisional linker; legacy within-frame extraction uses connected components, not an 8-pixel merge. |
| Temporal linking by spatial overlap | DIFFERENT_FROM_MANUSCRIPT | Recent provisional linker uses last-centroid distance, not overlap; authoritative legacy event logic is absent. |
| Approximately 720 manual events | CANNOT_VERIFY | 725 manual frame detections and 503 provisionally linked events exist; raw files do not define events. |
| Approximately 952 automated events | CANNOT_VERIFY | Derived catalog has 1,494 provisionally linked events; authoritative catalog/run definition is unset. |
| Approximately 650 matched events | CANNOT_VERIFY | Derived provisional match table contains 38 pairs, and its own documentation says it does not reproduce the manuscript count. |
| Sigmoid output with binary labels | DIFFERENT_FROM_MANUSCRIPT | Classifier has two logits, cross-entropy, and class-1 softmax score. Sigmoids occur only inside SE gates. |
| Patch test performance | CANNOT_VERIFY | Existing `patch_metrics.csv` describes validation, and no independent test split/export is identified. |
| Comparable manual/automated lifetimes | CANNOT_VERIFY | Manual frame points have no authoritative event IDs/start/end times. |
| Exposure-normalized seasonal comparison | NOT_IMPLEMENTED | Legacy results are counts; usable-hours accounting is absent. |

## Leakage and reproducibility assessment

There is direct evidence that the original/current training implementation is
vulnerable to source-image and observing-night leakage: it splits individual
patches and lacks source metadata. Whether identical nights actually crossed
the saved split is **not reconstructable** from `rippleData` filenames and no
saved split indices were found. This is evidence of missing protection, not
proof of a particular duplicated night in a particular run.

Other reproducibility blockers are: no canonical patch manifest; no
authoritative manual event catalog; no authoritative automated catalog or
matching thresholds; no record tying checkpoints to patch hashes/splits;
dirty/untracked historical inputs; stochastic validation augmentation; no
package/environment lock; and no usable-observation QC/exposure table.

## Required inputs before real rebuttal runs

1. A working ML environment containing the repository's scientific Python and
   PyTorch dependencies (and GPU allocation for the full grid).
2. A canonical patch manifest mapping every patch to source frame, timestamp,
   observing night, event (if known), label source, normalization, and QC.
3. Authoritative raw/processed image-root selection and variable/coordinate
   conventions, including site timezone and observing-night boundary.
4. An authoritative manual event catalog or explicit permission to derive
   events from frame points under a validation-selected common rule.
5. Field-of-view/invalid-pixel masks and image QC/exclusion metadata.
6. The catalog/matching provenance behind the approximately 720/952/650
   manuscript figures, if those figures are to be reproduced rather than
   replaced with a newly locked analysis.
7. Optional independent audit labels for automated-only candidates.

Until those inputs exist, real ablation, held-out deployment, hard-negative,
calibration, seasonal-cause, and final-archive conclusions must be `NOT_RUN`.
