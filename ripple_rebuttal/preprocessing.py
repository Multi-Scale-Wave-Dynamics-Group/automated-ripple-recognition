"""Pure-Python reference preprocessing and window-grid operations."""

from __future__ import annotations

import math
import random
from statistics import median
from typing import Iterable, Sequence


Matrix = list[list[float]]
Mask = list[list[bool]]


def _shape(image: Sequence[Sequence[float]]) -> tuple[int, int]:
    if not image or not image[0]:
        raise ValueError("image must be non-empty")
    width = len(image[0])
    if any(len(row) != width for row in image):
        raise ValueError("image rows must have equal length")
    return len(image), width


def _valid_values(image: Sequence[Sequence[float]], valid_mask: Sequence[Sequence[bool]] | None) -> list[float]:
    height, width = _shape(image)
    if valid_mask is not None and _shape(valid_mask) != (height, width):
        raise ValueError("valid mask shape does not match image")
    values = [
        float(image[y][x])
        for y in range(height)
        for x in range(width)
        if (valid_mask is None or valid_mask[y][x]) and math.isfinite(float(image[y][x]))
    ]
    if not values:
        raise ValueError("image has no finite valid pixels")
    return values


def time_difference(previous: Sequence[Sequence[float]], current: Sequence[Sequence[float]], *, absolute: bool = False) -> Matrix:
    """Return signed forward difference ``current - previous`` by default."""
    if _shape(previous) != _shape(current):
        raise ValueError("difference frames must have identical shapes")
    result = []
    for old_row, new_row in zip(previous, current):
        row = []
        for old, new in zip(old_row, new_row):
            value = float(new) - float(old)
            row.append(abs(value) if absolute else value)
        result.append(row)
    return result


def normalize(
    image: Sequence[Sequence[float]],
    *,
    method: str,
    epsilon: float = 1e-6,
    scale: float = 4.0,
    clip: tuple[float, float] = (0.0, 1.0),
    valid_mask: Sequence[Sequence[bool]] | None = None,
    invalid_fill: float = math.nan,
) -> Matrix:
    """Normalize with spatial MAD or matched mean/standard-deviation equation.

    MAD: ``0.5 * (x - median) / (scale * max(MAD, epsilon)) + 0.5``.
    Standard: replace median/MAD with mean/population standard deviation.
    Statistics use finite pixels selected by ``valid_mask``.
    """
    values = _valid_values(image, valid_mask)
    if epsilon <= 0 or scale <= 0:
        raise ValueError("epsilon and scale must be positive")
    if method == "mad":
        center = median(values)
        spread = median([abs(value - center) for value in values])
    elif method in {"standard", "mean_std"}:
        center = sum(values) / len(values)
        spread = math.sqrt(sum((value - center) ** 2 for value in values) / len(values))
    else:
        raise ValueError(f"unsupported normalization method: {method}")
    denominator = scale * max(spread, epsilon)
    low, high = clip
    height, width = _shape(image)
    result: Matrix = []
    for y in range(height):
        row: list[float] = []
        for x in range(width):
            value = float(image[y][x])
            valid = (valid_mask is None or bool(valid_mask[y][x])) and math.isfinite(value)
            if not valid:
                row.append(invalid_fill)
                continue
            transformed = 0.5 * (value - center) / denominator + 0.5
            row.append(min(high, max(low, transformed)))
        result.append(row)
    return result


def circular_fov_mask(height: int, width: int, radius_fraction: float = 0.95) -> Mask:
    if height <= 0 or width <= 0 or not 0 < radius_fraction <= 1:
        raise ValueError("invalid mask dimensions or radius fraction")
    cy, cx = (height - 1) / 2, (width - 1) / 2
    radius = radius_fraction * min(height, width) / 2
    return [[(y - cy) ** 2 + (x - cx) ** 2 <= radius**2 for x in range(width)] for y in range(height)]


def extract_patches(
    image: Sequence[Sequence[float]],
    patch_size: int,
    stride: int,
    *,
    valid_mask: Sequence[Sequence[bool]] | None = None,
    minimum_valid_fraction: float = 1.0,
) -> list[tuple[int, int, Matrix]]:
    height, width = _shape(image)
    if patch_size <= 0 or stride <= 0 or patch_size > min(height, width):
        raise ValueError("invalid patch size or stride")
    if valid_mask is not None and _shape(valid_mask) != (height, width):
        raise ValueError("valid mask shape does not match image")
    patches = []
    for y in range(0, height - patch_size + 1, stride):
        for x in range(0, width - patch_size + 1, stride):
            if valid_mask is not None:
                valid = sum(bool(valid_mask[yy][xx]) for yy in range(y, y + patch_size) for xx in range(x, x + patch_size))
                if valid / (patch_size * patch_size) < minimum_valid_fraction:
                    continue
            patches.append((x, y, [[float(v) for v in row[x:x + patch_size]] for row in image[y:y + patch_size]]))
    return patches


def reconstruct_score_map(
    height: int,
    width: int,
    windows: Iterable[tuple[int, int, int, float]],
) -> Matrix:
    """Average overlapping window scores over covered pixels; uncovered is NaN."""
    totals = [[0.0] * width for _ in range(height)]
    counts = [[0] * width for _ in range(height)]
    for x, y, size, score in windows:
        if x < 0 or y < 0 or x + size > width or y + size > height:
            raise ValueError("score window lies outside target image")
        for yy in range(y, y + size):
            for xx in range(x, x + size):
                totals[yy][xx] += float(score)
                counts[yy][xx] += 1
    return [[totals[y][x] / counts[y][x] if counts[y][x] else math.nan for x in range(width)] for y in range(height)]


def deterministic_augment(image: Sequence[Sequence[float]], seed: int) -> Matrix:
    """Reference deterministic dihedral augmentation for fixture/smoke tests."""
    result = [[float(value) for value in row] for row in image]
    rng = random.Random(seed)
    rotations = rng.randrange(4)
    for _ in range(rotations):
        result = [list(row) for row in zip(*result[::-1])]
    if rng.random() < 0.5:
        result = [row[::-1] for row in result]
    return result

