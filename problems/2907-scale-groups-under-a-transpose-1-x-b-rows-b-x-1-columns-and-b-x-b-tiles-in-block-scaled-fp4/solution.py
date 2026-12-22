import numpy as np

_FP4_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=float)
_FP4_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=float)


def _fp4_round_signed(values):
    abs_vals = np.abs(values)
    idx = np.searchsorted(_FP4_MIDS, abs_vals, side="right")
    mags = _FP4_MAGS[idx]
    signs = np.where(values < 0.0, -1.0, 1.0)
    return np.where(mags == 0.0, 0.0, signs * mags)


def _validate_inputs(W, b, mode):
    arr = np.asarray(W, dtype=float)
    if arr.ndim != 2:
        raise ValueError("W must be a 2-D array")
    b_int = int(b)
    if b_int <= 0:
        raise ValueError("b must be a positive integer")
    R, C = arr.shape
    if R % b_int != 0 or C % b_int != 0:
        raise ValueError("Both dimensions of W must be multiples of b")
    if mode not in ("row", "col", "tile"):
        raise ValueError("mode must be one of 'row', 'col', or 'tile'")
    return arr, b_int, R, C


def _quantize_grouped_view(groups):
    """Quantize a reshaped view where the last axes are the group dimensions."""
    reduce_axes = tuple(range(2, groups.ndim))
    max_abs = np.max(np.abs(groups), axis=reduce_axes, keepdims=True)
    scales = max_abs / 6.0

    # Zero-scale groups reconstruct as zeros without dividing by zero.
    nonzero = scales > 0.0
    ratios = np.zeros_like(groups)
    np.divide(groups, scales, out=ratios, where=nonzero)

    q = _fp4_round_signed(ratios)
    return q * scales


def quantize_groups(W, b, mode):
    """Reconstruction of W with one FP4 scale per row segment, column segment or tile."""
    arr, b_int, R, C = _validate_inputs(W, b, mode)
    n_r = R // b_int
    n_c = C // b_int

    if mode == "row":
        groups = arr.reshape(R, n_c, b_int)
        recon = _quantize_grouped_view(groups).reshape(R, C)
    elif mode == "col":
        # Shape (n_r, b_int, C) -> swap axes so each group is (C, n_r, b_int)
        groups = arr.reshape(n_r, b_int, C).transpose(2, 0, 1)
        recon = _quantize_grouped_view(groups).transpose(1, 2, 0).reshape(R, C)
    else:  # mode == "tile"
        groups = arr.reshape(n_r, b_int, n_c, b_int).transpose(0, 2, 1, 3)
        recon = _quantize_grouped_view(groups).transpose(0, 2, 1, 3).reshape(R, C)

    return recon


def group_stats(W, b, mode):
    """Return (lost, mse) for the chosen grouping."""
    arr, _, _, _ = _validate_inputs(W, b, mode)
    recon = quantize_groups(arr, b, mode)
    lost = int(np.sum((arr != 0.0) & (recon == 0.0)))
    mse = round(float(np.mean((arr - recon) ** 2)), 6)
    return (lost, mse)


def transpose_check(W, b, mode):
    """Return (consistent, n_diff) comparing quantize-then-transpose with transpose-then-quantize."""
    arr, _, _, _ = _validate_inputs(W, b, mode)
    A = quantize_groups(arr, b, mode).T
    B = quantize_groups(arr.T, b, mode)
    n_diff = int(np.sum(np.abs(A - B) > 1e-9))
    consistent = bool(n_diff == 0)
    return (consistent, n_diff)