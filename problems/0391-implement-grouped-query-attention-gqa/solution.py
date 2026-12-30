import numpy as np


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def grouped_query_attention(Q, K, V, num_heads, num_kv_heads):
    """
    Compute Grouped Query Attention.

    Args:
        Q: Query tensor, shape (batch_size, seq_len, num_heads * head_dim)
        K: Key tensor, shape (batch_size, seq_len, num_kv_heads * head_dim)
        V: Value tensor, shape (batch_size, seq_len, num_kv_heads * head_dim)
        num_heads: Number of query heads
        num_kv_heads: Number of key/value heads

    Returns:
        Output tensor, shape (batch_size, seq_len, num_heads * head_dim)
    """
    Q_arr = np.asarray(Q, dtype=np.float64)
    K_arr = np.asarray(K, dtype=np.float64)
    V_arr = np.asarray(V, dtype=np.float64)

    if Q_arr.ndim != 3 or K_arr.ndim != 3 or V_arr.ndim != 3:
        raise ValueError("Q, K, and V must all be 3D arrays.")
    if num_heads <= 0 or num_kv_heads <= 0:
        raise ValueError("num_heads and num_kv_heads must be positive integers.")
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})."
        )

    batch_size, seq_len, q_dim = Q_arr.shape
    if q_dim % num_heads != 0:
        raise ValueError(f"Q last dim ({q_dim}) is not divisible by num_heads ({num_heads}).")

    head_dim = q_dim // num_heads
    expected_kv_dim = num_kv_heads * head_dim
    if K_arr.shape != (batch_size, seq_len, expected_kv_dim) or V_arr.shape != (
        batch_size,
        seq_len,
        expected_kv_dim,
    ):
        raise ValueError(
            f"Expected K and V shapes {(batch_size, seq_len, expected_kv_dim)}, "
            f"got K={K_arr.shape}, V={V_arr.shape}."
        )

    num_groups = num_heads // num_kv_heads

    # (B, S, H, D) -> (B, H, S, D)
    Q_heads = Q_arr.reshape(batch_size, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)
    K_heads = K_arr.reshape(batch_size, seq_len, num_kv_heads, head_dim).transpose(0, 2, 1, 3)
    V_heads = V_arr.reshape(batch_size, seq_len, num_kv_heads, head_dim).transpose(0, 2, 1, 3)

    # Repeat each KV head for its group of query heads: (B, H_kv, S, D) -> (B, H, S, D)
    if num_groups > 1:
        K_heads = np.repeat(K_heads, repeats=num_groups, axis=1)
        V_heads = np.repeat(V_heads, repeats=num_groups, axis=1)

    scores = (Q_heads @ K_heads.transpose(0, 1, 3, 2)) / np.sqrt(head_dim)
    weights = _softmax(scores, axis=-1)
    context = weights @ V_heads  # (B, H, S, D)

    # (B, H, S, D) -> (B, S, H, D) -> (B, S, H * D)
    output = context.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, q_dim)
    return output