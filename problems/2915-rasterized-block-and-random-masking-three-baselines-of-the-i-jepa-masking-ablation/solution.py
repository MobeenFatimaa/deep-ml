import math
import numpy as np


def _rect_indices(grid_h: int, grid_w: int, top: int, left: int, h: int, w: int) -> list[int]:
    return [
        r * grid_w + c
        for r in range(top, top + h)
        for c in range(left, left + w)
    ]


def rasterized_masks(grid_h, grid_w, context_quadrant):
    """One quadrant is the context, the other three are the targets. Return (context, targets)."""
    if context_quadrant not in (0, 1, 2, 3):
        raise ValueError("context_quadrant must be 0, 1, 2, or 3.")
    if grid_h < 2 or grid_w < 2:
        raise ValueError("grid_h and grid_w must both be at least 2.")

    mid_r = grid_h // 2
    mid_c = grid_w // 2

    quadrants = [
        _rect_indices(grid_h, grid_w, 0, 0, mid_r, mid_c),                       # 0: top-left
        _rect_indices(grid_h, grid_w, 0, mid_c, mid_r, grid_w - mid_c),         # 1: top-right
        _rect_indices(grid_h, grid_w, mid_r, 0, grid_h - mid_r, mid_c),         # 2: bottom-left
        _rect_indices(grid_h, grid_w, mid_r, mid_c, grid_h - mid_r, grid_w - mid_c),  # 3: bottom-right
    ]

    context = quadrants[context_quadrant]
    targets = [quadrants[q] for q in range(4) if q != context_quadrant]
    return context, targets


def block_masks(grid_h, grid_w, block):
    """The target is the block (top, left, h, w), the context is the rest. Return (context, targets)."""
    if grid_h < 1 or grid_w < 1:
        raise ValueError("grid_h and grid_w must be at least 1.")

    top, left, h, w = (int(v) for v in block)
    if h < 1 or w < 1 or top < 0 or left < 0 or top + h > grid_h or left + w > grid_w:
        raise ValueError("block must be non-empty and lie inside the grid.")

    target_block = _rect_indices(grid_h, grid_w, top, left, h, w)
    target_set = set(target_block)
    total = grid_h * grid_w
    context = [i for i in range(total) if i not in target_set]
    return context, [target_block]


def random_masks(grid_h, grid_w, ratio, rng):
    """The target is a random set of patches, the context is the rest. Return (context, targets)."""
    if grid_h < 1 or grid_w < 1:
        raise ValueError("grid_h and grid_w must be at least 1.")
    if not (0.0 <= ratio <= 1.0):
        raise ValueError("ratio must be between 0 and 1 inclusive.")

    total = grid_h * grid_w
    k = int(math.floor(ratio * total + 0.5))
    k = min(total, max(0, k))

    perm = rng.permutation(total)
    target_block = sorted(int(i) for i in perm[:k])
    target_set = set(target_block)
    context = [i for i in range(total) if i not in target_set]
    return context, [target_block]


def mask_summary(grid_h, grid_w, context, targets):
    """Return a dict: context_ratio, target_ratio, num_targets, overlap, targets_next_to_context."""
    total = grid_h * grid_w
    context_set = {int(i) for i in context}

    target_union: set[int] = set()
    for block in targets:
        for idx in block:
            target_union.add(int(idx))

    overlap = len(context_set & target_union)

    adjacent_targets = 0
    for idx in target_union:
        r, c = divmod(idx, grid_w)
        neighbors = []
        if r > 0:
            neighbors.append((r - 1) * grid_w + c)
        if r + 1 < grid_h:
            neighbors.append((r + 1) * grid_w + c)
        if c > 0:
            neighbors.append(r * grid_w + (c - 1))
        if c + 1 < grid_w:
            neighbors.append(r * grid_w + (c + 1))

        if any(n in context_set for n in neighbors):
            adjacent_targets += 1

    targets_next_to_context = (
        adjacent_targets / len(target_union) if target_union else 0.0
    )

    return {
        "context_ratio": round(len(context_set) / total, 4),
        "target_ratio": round(len(target_union) / total, 4),
        "num_targets": len(targets),
        "overlap": overlap,
        "targets_next_to_context": round(targets_next_to_context, 4),
    }