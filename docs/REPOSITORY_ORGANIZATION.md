# Repository organization and retention policy

Audit date: 2026-08-21

This document separates the maintainable source repository from the much
larger working data directory. “Delete candidate” means review first; no raw
data, scientific result, model weight, or manuscript asset should be deleted
solely because it appears below.

## Keep in version control

These files define the software and should be included in a clean repository:

- `README.md`, `docs/`, and a license/citation file when supplied.
- `nets/`, `ripple_rebuttal/`, `ripple_audit/`,
  `ripple_candidate_audit/`, and `ripple_experiments/`.
- `analysis/` and `scripts/`, provided each script has a documented purpose.
- `configs/`, because thresholds, paths, seeds, and experiment choices are part
  of the scientific method.
- `tests/` and small test fixtures needed to run them.
- PBS job files (`*.pbs`) while they remain the supported HPC launch method.
- Small source annotations such as `ripple_locations2003.dat` and
  `ripple_locations2004.dat`, subject to data-sharing requirements.
- Manuscript and reviewer-response source files. Generated PDFs/DOCX files may
  instead be release artifacts if they can be rebuilt from source.
- A dependency specification. None is currently present; create a tested
  `environment.yml`, lock file, or `pyproject.toml` before release.
- Small manifests with provenance, hashes, units, coordinate conventions, and
  instructions for obtaining data and checkpoints that are stored elsewhere.

## Keep, but outside ordinary Git

These artifacts can be scientifically important but are too large or too
reproducible to mix with source code. Store them in a versioned data archive,
an institutional repository, or Git LFS/DVC when they must travel with a
release:

| Current path/pattern | Recommended treatment |
|---|---|
| `Nakamura_imager/`, `ALOASI_imager/`, `Mango_imager/` | Raw/processed observational archive; preserve externally with checksums and provenance |
| `rippleData*/`, `cropped_ripples*/` | Derived or labeled datasets; archive a fixed release and include a manifest |
| `*.pth`, `*.pt`, `previous_weight/`, run checkpoints | Keep only named canonical checkpoints; archive with model/config hash |
| `softmax*.pkl`, `tracer_traj_*.pkl` | Derived arrays; archive only when expensive or impossible to reproduce |
| `outputs/`, `revision_outputs/`, `runs/` | Generated runs; retain final tables, manifests, configs, and provenance, not every intermediate |
| `classified_plots*/`, `seasonal_plots*/`, `ripple_stats*/` | Generated analysis products; publish selected figures/tables as release artifacts |
| `reviewer1_response*/` | Preserve the final review package; archive superseded versions separately |

## Safe cleanup candidates

The following can normally be regenerated and are the lowest-risk deletion
candidates after confirming no process is running:

- Every `__pycache__/`, `.pytest_cache/`, and `*.pyc` file.
- Root scheduler logs such as `RRP_*.log`; keep a final log only when it is part
  of the provenance record.
- Empty scheduler logs and empty generated output directories.
- `.ipynb_checkpoints/`, editor swap files, and OS metadata.
- Duplicate encodings of the same movie after selecting the required format.
  The root currently has both `classified_ripples_movie.avi` and
  `classified_ripples_movie.mp4`; verify content before removing either.

The current Git index already tracks `nets/__pycache__/*.pyc`,
`softmax2003.pkl`, and `softmax2004.pkl`. The new ignore rules do not untrack
existing files. Remove the bytecode from a future commit; decide whether the
two score maps belong in a data release before removing them from Git history.

## Review carefully before deletion

These items look stale, duplicated, or superseded, but need a scientific owner
to confirm their status:

- `classify.py` versus `classify_new.py`, and `plot_classified.py` versus
  `plot_classified_new.py`. They target different data layouts, and the “new”
  variants contain suspicious shape/loop assumptions; do not treat them as
  drop-in replacements.
- `sythetic_generation.py` (misspelled legacy script),
  `synthetic_generation_diffusion.py`, and `sythetic_generation.ipynb`.
  Consolidate only after identifying which generated published data.
- `debug.ipynb` (about 100 MB), `debug_img.ipynb`, and `debug_nc.ipynb`.
  Extract reusable code into `scripts/`, clear notebook outputs, then delete or
  archive notebooks that do not document a reproducible analysis.
- Top-level `best_AdvancedRippleNet.pth` and `best_RippleSEModel.pth` versus
  `previous_weight/` and `runs/*/checkpoints/`. Select canonical checkpoints by
  metric, training config, and checksum before pruning duplicates.
- `reviewer1_response_radius100_archive_20260731/` and
  `seasonal_plots_legacy_pre_radius125_20260731/`. These are explicitly named
  archives; move them to archival storage after confirming the current results
  supersede them.
- `template_arxiv-2.tex` versus
  `manuscript_revised/template_arxiv_revised.tex`. Keep the submitted source and
  final revised source, but avoid ambiguous numbered copies.
- `reviewer1_audit.pbs`: it invokes `rebuttal_audit`, while the visible package
  is named `ripple_rebuttal`. Confirm whether an external module was intended.
- `cropped_ripples/ripple/`, which is empty, and other empty raw-data date
  directories. Empty directories are not tracked by Git but may encode missing
  data or an expected pipeline layout.

## Recommended target layout

```text
RRP/
├── README.md
├── pyproject.toml or environment.yml
├── configs/
├── docs/
├── jobs/                    # move PBS files here in a coordinated change
├── nets/
├── ripple_audit/
├── ripple_candidate_audit/
├── ripple_experiments/
├── ripple_rebuttal/
├── analysis/
├── scripts/
│   └── legacy/              # legacy root scripts after path/config cleanup
├── tests/
└── manuscript_revised/
```

Move PBS and legacy scripts only after replacing hard-coded repository paths,
adding command-line configuration, and updating documentation. Raw data and
generated results should live outside this source tree and be referenced by
configuration or environment variables.

## Suggested cleanup sequence

1. Commit source, configs, tests, documentation, and small annotations.
2. Add and test a dependency specification in a clean environment.
3. Choose canonical checkpoints and final result packages; record checksums.
4. Archive raw/derived data and retained run artifacts outside Git.
5. Remove caches, empty logs, and verified duplicate media.
6. Refactor legacy root scripts into configurable commands, then move them to
   `scripts/legacy/` or delete them when their behavior is covered by packages
   and tests.
