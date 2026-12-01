import numpy as np


def _invert_perm(perm):
    perm_arr = np.asarray(perm, dtype=int)
    inv = np.empty_like(perm_arr)
    inv[perm_arr] = np.arange(len(perm_arr), dtype=int)
    return inv


def augment(grid, k, flip, perm):
    """Rotate by k quarter turns, optionally flip left-right, then recolour with perm."""
    arr = np.asarray(grid, dtype=int)
    out = np.rot90(arr, k)
    if flip:
        out = np.fliplr(out)
    perm_arr = np.asarray(perm, dtype=int)
    return np.array(perm_arr[out], dtype=int, copy=True)


def undo(grid, k, flip, perm):
    """Invert augment(grid, k, flip, perm)."""
    arr = np.asarray(grid, dtype=int)
    inv_perm = _invert_perm(perm)
    out = inv_perm[arr]
    if flip:
        out = np.fliplr(out)
    out = np.rot90(out, -k)
    return np.array(out, dtype=int, copy=True)


def vote(solver, grid, augs, attempts=2):
    """Solve under every augmentation, undo each prediction and return the most common ones."""
    if attempts <= 0:
        return []

    base_grid = np.asarray(grid, dtype=int)
    counts = {}
    first_seen = {}
    order = 0

    for k, flip, perm in augs:
        aug_grid = augment(base_grid, k, flip, perm)
        raw_pred = solver(aug_grid)
        undone = undo(raw_pred, k, flip, perm)
        nested = undone.tolist()

        # Shape + values uniquely identify a 2-D grid without tuple-flattening ambiguity.
        key = (undone.shape, tuple(undone.ravel().tolist()))
        if key not in counts:
            counts[key] = 0
            first_seen[key] = order
            order += 1
        counts[key] += 1

    ranked_keys = sorted(counts.keys(), key=lambda key: (-counts[key], first_seen[key]))
    top_keys = ranked_keys[:attempts]

    results = []
    for shape, flat in top_keys:
        results.append(np.array(flat, dtype=int).reshape(shape).tolist())
    return results