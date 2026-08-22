"""Explicit coordinate conversion into the canonical image convention.

Canonical coordinates are zero based, ``x`` is the array column increasing
left-to-right, ``y`` is the array row increasing top-to-bottom, and arrays are
indexed ``image[y, x]`` with an upper-left origin.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CoordinateTransform:
    indexing: int = 0
    bin_factor: float = 1.0
    swap_axes: bool = False
    reflect_x: bool = False
    reflect_y: bool = False
    crop_x: float = 0.0
    crop_y: float = 0.0

    def apply(self, x: float, y: float, *, width: int, height: int) -> tuple[float, float]:
        """Apply ordered indexing, binning, swap, reflection, and crop steps."""
        if self.indexing not in (0, 1) or self.bin_factor <= 0:
            raise ValueError("indexing must be 0/1 and bin_factor must be positive")
        xx = (float(x) - self.indexing) / self.bin_factor
        yy = (float(y) - self.indexing) / self.bin_factor
        if self.swap_axes:
            xx, yy = yy, xx
        if self.reflect_x:
            xx = (width - 1) - xx
        if self.reflect_y:
            yy = (height - 1) - yy
        return xx - self.crop_x, yy - self.crop_y


def legacy_manual_to_inference(x: float, y: float, *, width: int, height: int) -> tuple[float, float]:
    """Map the archive's one-based manual convention to the inference frame.

    The source columns are not conventional image x/y.  Repository plotting
    history plus an archive-wide alignment audit establish the mapping below.
    ``height`` is accepted to make the non-square target explicit.
    """
    del height
    return float(width) - float(y), float(width) - float(x)


def rotate90_ccw_reshape_false(x: float, y: float, *, width: int, height: int) -> tuple[float, float]:
    """Exact pixel-center transform used by scipy rotate(..., 90, reshape=False)."""
    return float(x) * 0 + (width - 1) / 2 + (float(y) - (height - 1) / 2), (height - 1) / 2 - (float(x) - (width - 1) / 2)


def in_bounds(x: float, y: float, *, width: int, height: int) -> bool:
    return math.isfinite(x) and math.isfinite(y) and 0 <= x < width and 0 <= y < height


def point_support_box(x: float, y: float, *, size: int = 41) -> tuple[float, float, float, float]:
    if size <= 0 or size % 2 == 0:
        raise ValueError("support size must be a positive odd integer")
    half = size // 2
    return x - half, y - half, x + half + 1, y + half + 1

