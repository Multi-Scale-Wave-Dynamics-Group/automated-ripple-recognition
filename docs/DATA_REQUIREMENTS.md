# Data requirements and blockers

## Patch manifest

Required columns are image_or_patch_id, source_filename, timestamp,
class_label, source_catalog, quality_control_status, and a content patch_hash.
Observing-night and event IDs should be supplied when known. Derived manifests
add year, month, season, split, repeat, and seed. The current rippleData names
do not map patches to source timestamps/nights/events, so that folder alone
cannot support leakage-free experiments.

## Full images and QC

The image manifest must identify the NetCDF variable, timestamp, site/timezone,
field-of-view mask, invalid pixels, raw/difference provenance, cadence,
usable/excluded status, and exclusion reason. Missing or malformed rows remain
in QC logs. The Nakamura archive was usable with the project Conda
environment. For the manual-validation scope, the selected root is
`Nakamura_imager`, and all 10,864 images from the 60 manual-study date
directories loaded successfully. A field-of-view mask, per-frame QC policy
beyond load validity, and verified timestamp/cadence metadata remain missing.

## Manual and audit labels

Matching needs event IDs or timestamp detections, centroids, and preferably
masks/bounding boxes. Supplied DAT files are frame points without authoritative
events/lifetimes.

Allowed audit labels are clear_ripple_like, clear_non_ripple_or_artifact,
ambiguous, duplicate_or_fragment, and insufficient_data. Ambiguous candidates
never become training labels.

## Software and compute

Real runs require compatible NumPy, pandas, PyTorch, torchvision, Pillow,
xarray, netCDF4, scikit-learn, SciPy/scikit-image, and matplotlib. The
user-requested `/glade/campaign/univ/uerf0005/.venv` lacks several of these.
The existing `/glade/work/jiahuih/conda-envs/RRP_env` supplies them and was
used directly by PBS. CUDA was unavailable on the login node but available in
all 60 GPU array tasks. No package or external data was downloaded.
