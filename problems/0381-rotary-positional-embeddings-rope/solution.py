import numpy as np


def apply_rope(
    x: np.ndarray, positions: np.ndarray, base: float = 10000.0
) -> np.ndarray:
    """
    Apply Rotary Positional Embeddings (RoPE) to input embeddings.

    Args:
        x: Input embeddings of shape (seq_len, d), d must be even
        positions: Position indices of shape (seq_len,)
        base: Base for frequency computation (default: 10000.0)

    Returns:
        Embeddings with rotary positional encoding applied, shape (seq_len, d)
    """
    x = np.asarray(x, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)

    seq_len, d = x.shape
    if d % 2 != 0:
        raise ValueError(f"Embedding dimension d must be even, got {d}.")

    # Pair indices i = 0, 1, ..., d/2 - 1 -> shape (d/2,)
    half_d = d // 2
    pair_indices = np.arange(half_d, dtype=np.float64)
    inv_freq = base ** (-2.0 * pair_indices / d)

    # Rotation angles: shape (seq_len, d/2)
    angles = positions[:, None] * inv_freq[None, :]
    cos = np.cos(angles)
    sin = np.sin(angles)

    # Split consecutive pairs: even indices (0, 2, ...) and odd indices (1, 3, ...)
    x_even = x[:, 0::2]
    x_odd = x[:, 1::2]

    # Apply 2D rotation to each pair
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos

    # Interleave back to shape (seq_len, d)
    out = np.empty_like(x)
    out[:, 0::2] = out_even
    out[:, 1::2] = out_odd

    return out