import numpy as np


def _is_power_of_two(k):
    return isinstance(k, (int, np.integer)) and not isinstance(k, bool) and k >= 1 and (k & (k - 1)) == 0


def _hadamard_matrix(n):
    if not _is_power_of_two(n):
        raise ValueError(f"n must be a positive power of two, got {n}")
    h = np.array([[1.0]], dtype=float)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def _validate_1d_blocks(x, n):
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or n <= 0 or arr.size % n != 0:
        raise ValueError(f"Input length must be a non-zero multiple of block size n={n}")
    return arr


def random_signs(n, seed):
    """Return n signs (+1 or -1) drawn from the seed."""
    if not _is_power_of_two(n):
        raise ValueError(f"n must be a power of two, got {n}")
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 2, size=n)
    return [1 if int(bit) == 0 else -1 for bit in b]


def rht(x, signs):
    """Random Hadamard transform of each block of len(signs) values."""
    n = len(signs)
    h = _hadamard_matrix(n)
    arr = _validate_1d_blocks(x, n)
    d = np.asarray(signs, dtype=float)
    if np.any((d != 1.0) & (d != -1.0)):
        raise ValueError("All entries in signs must be +1 or -1")

    blocks = arr.reshape(-1, n)
    y_blocks = ((blocks * d) @ h) / np.sqrt(n)
    return y_blocks.reshape(-1)


def rht_inverse(y, signs):
    """Undo rht."""
    n = len(signs)
    h = _hadamard_matrix(n)
    arr = _validate_1d_blocks(y, n)
    d = np.asarray(signs, dtype=float)
    if np.any((d != 1.0) & (d != -1.0)):
        raise ValueError("All entries in signs must be +1 or -1")

    blocks = arr.reshape(-1, n)
    x_blocks = ((blocks @ h) / np.sqrt(n)) * d
    return x_blocks.reshape(-1)


def s2f6_quantize(x, n, scales=None):
    """Block-scaled S2F6: return (codes, scales, x_hat)."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n <= 0:
        raise ValueError(f"Block size n must be a positive integer, got {n}")
    arr = _validate_1d_blocks(x, n)
    num_blocks = arr.size // n
    blocks = arr.reshape(num_blocks, n)

    if scales is None:
        used_scales = []
        for blk in blocks:
            peak = float(np.max(np.abs(blk)))
            s = 1.0 if peak == 0.0 else peak / (127.0 / 64.0)
            used_scales.append(s)
    else:
        if len(scales) != num_blocks:
            raise ValueError(
                f"Expected {num_blocks} scales for {num_blocks} blocks, got {len(scales)}"
            )
        used_scales = [float(s) for s in scales]
        if any(s <= 0.0 or not np.isfinite(s) for s in used_scales):
            raise ValueError("All scales must be positive finite numbers")

    codes_list = []
    x_hat_blocks = np.empty_like(blocks, dtype=float)

    for idx, s in enumerate(used_scales):
        q = np.clip(np.round(64.0 * blocks[idx] / s), -128, 127).astype(int)
        codes_list.extend(int(c) for c in q)
        x_hat_blocks[idx] = s * q / 64.0

    return codes_list, used_scales, x_hat_blocks.reshape(-1)


def combine_roundtrip(x, n, seed):
    """Quantization round trip with and without the transform: maxima, mean squared errors, bits per value."""
    signs = random_signs(n, seed)
    arr = _validate_1d_blocks(x, n)

    _, _, x_hat_plain = s2f6_quantize(arr, n)

    y = rht(arr, signs)
    _, _, y_hat = s2f6_quantize(y, n)
    x_hat_rht = rht_inverse(y_hat, signs)

    max_abs_plain = float(np.max(np.abs(arr)))
    max_abs_rht = float(np.max(np.abs(y)))
    mse_plain = float(np.mean((x_hat_plain - arr) ** 2))
    mse_rht = float(np.mean((x_hat_rht - arr) ** 2))
    bits_per_value = (8 * n + 8) / n

    return {
        "max_abs_plain": round(max_abs_plain, 6),
        "max_abs_rht": round(max_abs_rht, 6),
        "mse_plain": round(mse_plain, 6),
        "mse_rht": round(mse_rht, 6),
        "bits_per_value": round(bits_per_value, 6),
    }