#!/usr/bin/env bash
set -u

repo_root="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
output_root="${OUTPUT_ROOT:-${repo_root}/outputs}"
config="${REBUTTAL_CONFIG:-${repo_root}/configs/rebuttal/pipeline.yaml}"
dry_flag=()
if [[ "${DRY_RUN:-0}" == "1" ]]; then dry_flag=(--dry-run); fi

python -m ripple_rebuttal.cli audit --config "${config}" --output-root "${output_root}" --resume "${dry_flag[@]}"
python -m ripple_rebuttal.cli validate-data --config "${config}" --output-root "${output_root}" --resume "${dry_flag[@]}" \
  --raw-image-root "${RAW_IMAGE_ROOT:-}" --patch-data-root "${PATCH_DATA_ROOT:-}" \
  --manual-catalog "${MANUAL_CATALOG_PATH:-}" --annotation-path "${ANNOTATION_PATH:-}" \
  ${PATCH_MANIFEST:+--manifest "${PATCH_MANIFEST}"}

if [[ -z "${PATCH_MANIFEST:-}" ]]; then
  echo "NOT_RUN: set PATCH_MANIFEST to a source-linked patch manifest before split/training stages" >&2
  exit 2
fi

python -m ripple_rebuttal.cli create-splits --config "${repo_root}/configs/rebuttal/split_config.yaml" \
  --manifest "${PATCH_MANIFEST}" --output-root "${output_root}" --resume "${dry_flag[@]}"
python -m ripple_rebuttal.cli ablation-grid --config "${config}" --output-root "${output_root}" \
  --patch-data-root "${PATCH_DATA_ROOT:-}" --resume "${dry_flag[@]}"
python -m ripple_rebuttal.cli summarize --config "${config}" --output-root "${output_root}" --resume "${dry_flag[@]}"
