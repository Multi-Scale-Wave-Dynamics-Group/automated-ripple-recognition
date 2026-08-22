# automated-ripple-recognition
cat << 'EOF' > README.md
# Automated Ripple Recognition (RRP-NET)

Deep-learning framework for automatic detection of ripple-scale gravity wave instabilities in mesospheric OH airglow imagery.

This repository implements the Ripple Recognition Pipeline (RRP-NET), combining convolutional neural networks (CNNs), squeeze-and-excitation (SE) mechanisms, and post-processing analysis to detect and characterize ripple structures associated with atmospheric instabilities.

---

## Overview

Ripple structures are small-scale (5–15 km), short-lived features observed in mesospheric airglow imagery. They are signatures of gravity wave breaking and dynamical instabilities.

This framework supports:

- Training CNN-based ripple classifiers
- Generating synthetic ripple datasets
- NetCDF preprocessing and time differencing
- Sliding-window inference on full airglow images
- Probability map reconstruction and smoothing
- Ripple detection, contour extraction, and filtering
- Event-level statistical analysis

---