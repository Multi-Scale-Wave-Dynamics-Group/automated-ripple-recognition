# Reproducibility

Supported environment variables are REPO_ROOT, RAW_IMAGE_ROOT,
PATCH_DATA_ROOT, MANUAL_CATALOG_PATH, ANNOTATION_PATH, OUTPUT_ROOT, and
AUDIT_LABEL_PATH. PATCH_MANIFEST is used by the orchestration wrapper because
a patch folder cannot establish night/event provenance by itself.

Run tests:

    /glade/work/jiahuih/conda-envs/RRP_env/bin/python \
      -m unittest discover -s tests -v

## Manual-catalog retrospective run

Prepare the 2003/2004 point annotations and all images from their archive
dates:

    /glade/work/jiahuih/conda-envs/RRP_env/bin/python \
      -m ripple_rebuttal.manual_validation prepare \
      --raw-root Nakamura_imager \
      --manual ripple_locations2003.dat ripple_locations2004.dat \
      --output outputs/manual_validation/prepared

Submit the resumable 60-night GPU array and then aggregate after it succeeds:

    qsub manual_validation_infer.pbs
    qsub -W 'depend=afterok:<array-job-id>[].desched1' \
      manual_validation_aggregate.pbs

The completed run used array job `6835280[].desched1`. The first dependent
aggregation job exposed an archive-scale quadratic linker and was stopped.
After sparse component matching, active-track pruning, and a 29-test pass,
aggregation completed as job `6835744.desched1` in the shared `develop`
queue. Raw patch scores are cached by checkpoint/preprocessing key, so the
inference array need not be rerun for post-processing changes.

Important reproduction values for this retrospective run are: 41-pixel
patch, 5-pixel stride, legacy spatial MAD, two-logit class-1 softmax model
score, threshold 0.90, minimum connected-component area 100, maximum
eccentricity 0.95, 2-minute nominal cadence, 8-pixel temporal centroid gate,
and 20-pixel manual/automated match gate. The 0.90 value reproduces audited
legacy extraction code and differs from the manuscript's reported 0.99.

Inspect commands:

    python -m ripple_rebuttal.cli --help

Validate without fitting:

    python -m ripple_rebuttal.cli validate-data \
      --config configs/rebuttal/pipeline.yaml \
      --raw-image-root "$RAW_IMAGE_ROOT" \
      --patch-data-root "$PATCH_DATA_ROOT" \
      --manual-catalog "$MANUAL_CATALOG_PATH" \
      --annotation-path "$ANNOTATION_PATH" \
      --manifest "$PATCH_MANIFEST" --dry-run

Create repeated splits:

    python -m ripple_rebuttal.cli create-splits \
      --config configs/rebuttal/split_config.yaml \
      --manifest "$PATCH_MANIFEST" --output-root "$OUTPUT_ROOT"

Dry-run the ablation grid:

    python -m ripple_rebuttal.cli ablation-grid \
      --config configs/rebuttal/pipeline.yaml \
      --patch-data-root "$PATCH_DATA_ROOT" \
      --output-root "$OUTPUT_ROOT" --dry-run

Run one configuration:

    python -m ripple_rebuttal.cli train \
      --config configs/rebuttal/ablation_mad_secnn.yaml \
      --patch-data-root "$PATCH_DATA_ROOT" --output-root "$OUTPUT_ROOT"

The other entry points are infer, build-events, match-catalogs,
audit-montages, ingest-audit-labels, calibration, train-hard-negative,
sweep-postprocess, reconstruct-lifetimes, calculate-exposure, final-catalog,
and summarize.

After validation choices are locked, the held-out deployment command is:

    python -m ripple_rebuttal.cli infer \
      --config configs/rebuttal/final_model.yaml \
      --checkpoint /path/to/locked_checkpoint.pth \
      --split-manifest /path/to/night_splits.csv --split test \
      --raw-image-root "$RAW_IMAGE_ROOT" --output-root "$OUTPUT_ROOT" --resume

Only after that result is frozen, the descriptive archive command is:

    python -m ripple_rebuttal.cli final-catalog \
      --config configs/rebuttal/final_model.yaml \
      --patch-data-root "$PATCH_DATA_ROOT" \
      --raw-image-root "$RAW_IMAGE_ROOT" --output-root "$OUTPUT_ROOT" --resume

Complete resumable wrapper:

    REPO_ROOT="$PWD" OUTPUT_ROOT="$PWD/outputs" \
    PATCH_MANIFEST=/path/to/patch_manifest.csv \
    RAW_IMAGE_ROOT=/path/to/images PATCH_DATA_ROOT=/path/to/patches \
    MANUAL_CATALOG_PATH=/path/to/manual.csv \
    bash scripts/run_rebuttal.sh

Set DRY_RUN=1 to validate and estimate work.

Submit the GPU workflow only after canonical paths exist:

    qsub -v REPO_ROOT="$PWD",OUTPUT_ROOT="$PWD/outputs",\
PATCH_MANIFEST=/path/to/patch_manifest.csv,\
RAW_IMAGE_ROOT=/path/to/images,PATCH_DATA_ROOT=/path/to/patches,\
MANUAL_CATALOG_PATH=/path/to/manual.csv rebuttal_pipeline.pbs

The job requests one GPU, 16 CPUs, 128 GB, and 12 hours on project UERF0005.
It uses /glade/work/jiahuih/conda-envs/RRP_env/bin/python by default and asserts
that CUDA is available before training.

Every stage has a configuration-hash run directory and atomic status.json.
It records UTC time, git commit/dirty state, config, platform/package versions,
CUDA, and cuDNN. --resume skips a completed hash-identical stage. Publication
runs should start from a committed tree and archive configs/manifests/checksums.
