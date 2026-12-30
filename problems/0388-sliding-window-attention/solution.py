import numpy as np


def sliding_window_attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, window_size: int
) -> np.ndarray:
    """
    Compute sliding window attention.

    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_v)
        window_size: Number of positions to the left and right each query can attend to

    Returns:
        Output matrix of shape (seq_len, d_v), rounded to 4 decimal places.
    """
    Q_arr = np.asarray(Q, dtype=np.float64)
    K_arr = np.asarray(K, dtype=np.float64)
    V_arr = np.asarray(V, dtype=np.float64)

    if Q_arr.ndim != 2 or K_arr.ndim != 2 or V_arr.ndim != 2:
        raise ValueError("Q, K, and V must all be 2D arrays.")
    if Q_arr.shape[0] != K_arr.shape[0] or K_arr.shape[0] != V_arr.shape[0]:
        raise ValueError("Q, K, and V must have the same sequence length.")
    if Q_arr.shape[1] != K_arr.shape[1]:
        raise ValueError("Q and K must have the same feature dimension d_k.")
    if window_size < 0:
        raise ValueError(f"window_size must be non-negative, got {window_size}")

    seq_len, d_k = Q_arr.shape
    if seq_len == 0:
        return np.zeros((0, V_arr.shape[1]), dtype=np.float64)

    # 1. Scaled dot-product scores
    scores = (Q_arr @ K_arr.T) / np.sqrt(d_k)

    # 2. Local window mask: |i - j| <= window_size
    positions = np.arange(seq_len)
    in_window = np.abs(positions[:, None] - positions[None, :]) <= window_size

    masked_scores = np.where(in_window, scores, -np.inf)

    # 3. Numerically stable row-wise softmax
    row_max = np.max(masked_scores, axis=-1, keepdims=True)
    exp_scores = np.where(in_window, np.exp(masked_scores - row_max), 0.0)
    weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    # 4. Weighted sum of values
    output = weights @ V_arr
    return np.round(output, 4)