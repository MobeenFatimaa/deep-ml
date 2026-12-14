import numpy as np

FP4_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _validate_scale(s):
    if isinstance(s, bool) or not np.isfinite(s) or s <= 0.0:
        raise ValueError(f"Scale s must be positive and finite, got {s}")
    return float(s)


def _sign(v):
    if v > 0.0:
        return 1.0
    if v < 0.0:
        return -1.0
    return 0.0


def _unrounded_requantize_pair(v, s):
    s = _validate_scale(s)
    v_float = float(v)
    if not np.isfinite(v_float):
        raise ValueError(f"Value v must be finite, got {v}")

    m = abs(v_float) / s
    lo, hi, p_up = fp4_neighbors(m)
    sgn = _sign(v_float)

    exp_mag = lo + p_up * (hi - lo)
    expected = sgn * s * exp_mag

    if lo == hi:
        nearest_mag = lo
    elif (m - lo) <= (hi - m):
        nearest_mag = lo
    else:
        nearest_mag = hi
    nearest = sgn * s * nearest_mag

    return float(expected), float(nearest)


def fp4_neighbors(m):
    """Return (lo, hi, p_up) for a non-negative scaled magnitude m on the FP4 grid."""
    if isinstance(m, bool) or not np.isfinite(m) or m < 0.0:
        raise ValueError(f"m must be a non-negative finite number, got {m}")

    m_float = float(m)
    max_g = FP4_GRID[-1]
    if m_float > max_g:
        return (max_g, max_g, 0.0)

    for idx, g in enumerate(FP4_GRID):
        if m_float == g:
            return (g, g, 0.0)
        if m_float < g:
            lo = FP4_GRID[idx - 1]
            hi = g
            p_up = (m_float - lo) / (hi - lo)
            return (float(lo), float(hi), float(p_up))

    return (max_g, max_g, 0.0)


def requantize_value(v, s):
    """Return (expected value under stochastic rounding, round-to-nearest value) for v under scale s."""
    expected, nearest = _unrounded_requantize_pair(v, s)
    return (round(expected, 6), round(nearest, 6))


def requantize_stochastic(values, s, seed):
    """Re-quantize one block with stochastic rounding, one seeded uniform draw per element."""
    s = _validate_scale(s)
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError("values must be a 1-D sequence or array")

    n = arr.shape[0]
    rng = np.random.default_rng(seed)
    draws = rng.random(n)

    if n == 0:
        return []

    result = []
    for v, u in zip(arr, draws):
        if not np.isfinite(v):
            raise ValueError(f"All values must be finite, got {v}")
        lo, hi, p_up = fp4_neighbors(abs(float(v)) / s)
        chosen_mag = hi if float(u) < p_up else lo
        val = _sign(float(v)) * s * chosen_mag
        result.append(round(float(val), 6))

    return result


def rounding_bias(values, s):
    """Return (bias_stochastic, bias_nearest): mean of (re-quantized - original) over the block."""
    s = _validate_scale(s)
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.shape[0] == 0:
        raise ValueError("values must be a non-empty 1-D sequence or array")

    exp_diffs = []
    near_diffs = []
    for v in arr:
        exp_val, near_val = _unrounded_requantize_pair(v, s)
        exp_diffs.append(exp_val - float(v))
        near_diffs.append(near_val - float(v))

    bias_stochastic = float(np.mean(exp_diffs))
    bias_nearest = float(np.mean(near_diffs))
    return (round(bias_stochastic, 6), round(bias_nearest, 6))