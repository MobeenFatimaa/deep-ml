import math
import numpy as np


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def block_size(grid_h, grid_w, scale, aspect_ratio):
    """Return (h, w): the block size in whole patches for a scale and an aspect ratio h / w."""
    if not (0.0 < scale <= 1.0) or aspect_ratio <= 0.0:
        raise ValueError("scale must be in (0, 1] and aspect_ratio must be positive.")
    if grid_h < 1 or grid_w < 1:
        raise ValueError("grid_h and grid_w must be at least 1.")

    area = scale * grid_h * grid_w
    h_real = math.sqrt(area * aspect_ratio)
    w_real = math.sqrt(area / aspect_ratio)

    h = min(grid_h, max(1, _round_half_up(h_real)))
    w = min(grid_w, max(1, _round_half_up(w_real)))
    return (int(h), int(w))


def block_indices(grid_h, grid_w, top, left, h, w):
    """Return the row-major patch indices of the block, in increasing order."""
    if h < 1 or w < 1:
        raise ValueError("h and w must be at least 1.")
    if top < 0 or left < 0 or top + h > grid_h or left + w > grid_w:
        raise ValueError("Block lies outside the grid.")

    indices: list[int] = []
    for r in range(top, top + h):
        row_offset = r * grid_w
        for c in range(left, left + w):
            indices.append(row_offset + c)
    return indices


def sample_block(grid_h, grid_w, scale_range, aspect_range, rng):
    """Draw a scale, an aspect ratio and a top-left corner; return (top, left, h, w)."""
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    aspect_ratio = float(rng.uniform(aspect_range[0], aspect_range[1]))

    h, w = block_size(grid_h, grid_w, scale, aspect_ratio)

    top = int(rng.integers(0, grid_h - h + 1))
    left = int(rng.integers(0, grid_w - w + 1))
    return (top, left, h, w)