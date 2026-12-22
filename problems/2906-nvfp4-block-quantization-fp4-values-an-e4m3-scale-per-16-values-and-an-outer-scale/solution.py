import bisect
import math
import numpy as np


def _build_e4m3_grid():
    vals = []
    # Subnormals: k * 2^-9 for k = 1..7
    for k in range(1, 8):
        vals.append(k * (2.0**-9))
    # Normals: (1 + m/8) * 2^e for e in -6..8, m in 0..7, excluding (8, 7)
    for e in range(-6, 9):
        for m in range(8):
            if e == 8 and m == 7:
                continue
            vals.append((1.0 + m / 8.0) * (2.0**e))
    return sorted(set(vals))


_E4M3_GRID = _build_e4m3_grid()
_E4M3_MIN = _E4M3_GRID[0]
_E4M3_MAX = _E4M3_GRID[-1]

_FP4_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=float)
_FP4_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=float)


def _validate_blocks(x):
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or arr.shape[0] == 0 or arr.shape[0] % 16 != 0:
        raise ValueError("x must be a 1-D sequence whose length is a positive multiple of 16")
    return arr


def _fp4_round_signed(values):
    abs_vals = np.abs(values)
    idx = np.searchsorted(_FP4_MIDS, abs_vals, side="right")
    mags = _FP4_MAGS[idx]
    signs = np.where(values < 0.0, -1.0, 1.0)
    q = np.where(mags == 0.0, 0.0, signs * mags)
    return q


def e4m3_round(x):
    """Nearest positive E4M3 value to x >= 0 (ties to the larger value)."""
    val = float(x)
    if val <= _E4M3_MIN:
        return float(_E4M3_MIN)
    if val >= _E4M3_MAX:
        return float(_E4M3_MAX)

    pos = bisect.bisect_left(_E4M3_GRID, val)
    if pos == 0:
        return float(_E4M3_GRID[0])
    if pos >= len(_E4M3_GRID):
        return float(_E4M3_GRID[-1])

    lo = _E4M3_GRID[pos - 1]
    hi = _E4M3_GRID[pos]
    # Exact tie (val - lo == hi - val) goes to the larger value (hi).
    if (val - lo) < (hi - val):
        return float(lo)
    return float(hi)


def nvfp4_quantize(x, outer_scale=1.0):
    """Return (q, scales, x_hat) for blocks of 16 with an E4M3 block scale."""
    c = float(outer_scale)
    if c <= 0.0:
        raise ValueError("outer_scale must be positive")

    arr = _validate_blocks(x)
    n = arr.shape[0]
    blocks = arr.reshape(-1, 16)

    block_max = np.max(np.abs(blocks), axis=1)
    scales = np.array([e4m3_round(a / (6.0 * c)) for a in block_max], dtype=float)

    denom = (scales * c)[:, None]
    q_blocks = _fp4_round_signed(blocks / denom)
    x_hat_blocks = q_blocks * denom

    q = q_blocks.reshape(n)
    x_hat = x_hat_blocks.reshape(n)
    return q, scales, x_hat


def pow2_quantize(x):
    """Return (q, scales, x_hat) for blocks of 16 with a power-of-two block scale."""
    arr = _validate_blocks(x)
    n = arr.shape[0]
    blocks = arr.reshape(-1, 16)

    block_max = np.max(np.abs(blocks), axis=1)
    scales = np.ones(blocks.shape[0], dtype=float)
    for i, a in enumerate(block_max):
        if a > 0.0:
            k = math.ceil(math.log2(a / 6.0))
            scales[i] = 2.0**k

    denom = scales[:, None]
    q_blocks = _fp4_round_signed(blocks / denom)
    x_hat_blocks = q_blocks * denom

    q = q_blocks.reshape(n)
    x_hat = x_hat_blocks.reshape(n)
    return q, scales, x_hat


def quantization_mse(x, outer_scale=1.0):
    """Return (mse_nvfp4, mse_pow2) as Python floats."""
    arr = _validate_blocks(x)
    _, _, x_hat_nvfp4 = nvfp4_quantize(arr, outer_scale=outer_scale)
    _, _, x_hat_pow2 = pow2_quantize(arr)

    mse_nvfp4 = float(np.mean((arr - x_hat_nvfp4) ** 2))
    mse_pow2 = float(np.mean((arr - x_hat_pow2) ** 2))
    return mse_nvfp4, mse_pow2