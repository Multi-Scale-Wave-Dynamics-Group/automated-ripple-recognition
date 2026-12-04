# MAD/SE ablation and visibility-study commands

Inputs may be supplied in the YAML files or with `REPO_ROOT`,
`RAW_IMAGE_ROOT`, `PATCH_DATA_ROOT`/`PATCH_MANIFEST`,
`MANUAL_CATALOG_PATH`, `AUTOMATED_CATALOG_PATH`, `MODEL_OUTPUT_ROOT`, and
`OUTPUT_ROOT`. Human forms use the four `REVIEWER_*_SESSION*` paths. No source
catalog is overwritten.

```bash
python -m ripple_experiments audit \
  --config configs/mad_se_experiment.yaml --dry-run

python -m ripple_experiments create-splits \
  --config configs/mad_se_experiment.yaml

python -m ripple_experiments run-ablation \
  --config configs/mad_se_experiment.yaml

python -m ripple_experiments evaluate-patches \
  --config configs/mad_se_experiment.yaml

python -m ripple_experiments evaluate-full-images \
  --config configs/mad_se_experiment.yaml

python -m ripple_experiments summarize-ablation \
  --config configs/mad_se_experiment.yaml

python -m ripple_experiments build-visibility-pool \
  --config configs/human_visibility.yaml

python -m ripple_experiments make-visibility-sessions \
  --config configs/human_visibility.yaml

python -m ripple_experiments ingest-visibility-reviews \
  --config configs/human_visibility.yaml \
  --reviewer-a-session1 "$REVIEWER_A_SESSION1" \
  --reviewer-a-session2 "$REVIEWER_A_SESSION2" \
  --reviewer-b-session1 "$REVIEWER_B_SESSION1" \
  --reviewer-b-session2 "$REVIEWER_B_SESSION2"

python -m ripple_experiments analyze-visibility \
  --config configs/human_visibility.yaml

python -m ripple_experiments write-manuscript-text \
  --config configs/mad_se_experiment.yaml \
  --visibility-config configs/human_visibility.yaml
```

Every command accepts `--dry-run`. The current configuration intentionally
sets `input_representation.status: unverified`; `run-ablation` refuses to fit
models in that state and writes a 12-row `NA` master table with an explicit
`NOT_RUN_UNVERIFIED_COMMON_INPUT` status. Do not change the status to
`verified` without documenting the upstream `IMAGEDATA0` generating equation
or replacing it with an explicit raw-frame difference manifest.

After the common input is verified, select the conventional scale `k` using
training frames only, freeze it, and record its clipping comparison. Visibility
sessions additionally require an approved case-pool input and verified
negative controls. The private randomization key must remain outside reviewer
materials.
