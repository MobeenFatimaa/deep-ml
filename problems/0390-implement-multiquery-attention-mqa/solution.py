import numpy as np


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def multiquery_attention(
    X: np.ndarray,
    W_queries: list[np.ndarray],
    W_key: np.ndarray,
    W_value: np.ndarray,
    W_out: np.ndarray,
) -> np.ndarray:
    """
    Compute Multi-Query Attention (MQA).

    Args:
        X: Input sequence of shape (seq_len, d_model)
        W_queries: List of query projection matrices, each of shape (d_model, d_k)
        W_key: Shared key projection matrix of shape (d_model, d_k)
        W_value: Shared value projection matrix of shape (d_model, d_v)
        W_out: Output projection matrix of shape (num_heads * d_v, d_model)

    Returns:
        Output matrix of shape (seq_len, d_model), rounded to 4 decimal places.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    W_key_arr = np.asarray(W_key, dtype=np.float64)
    W_value_arr = np.asarray(W_value, dtype=np.float64)
    W_out_arr = np.asarray(W_out, dtype=np.float64)

    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D X of shape (seq_len, d_model), got {X_arr.shape}")
    if not W_queries:
        raise ValueError("W_queries must contain at least one projection matrix.")

    seq_len, d_model = X_arr.shape
    if W_key_arr.shape[0] != d_model or W_value_arr.shape[0] != d_model:
        raise ValueError("W_key and W_value must have first dimension equal to d_model.")

    # 1. Shared Key and Value projections
    K = X_arr @ W_key_arr  # (seq_len, d_k)
    V = X_arr @ W_value_arr  # (seq_len, d_v)

    # 2. Per-head Query projection + scaled dot-product attention
    head_outputs = []
    for W_q in W_queries:
        W_q_arr = np.asarray(W_q, dtype=np.float64)
        if W_q_arr.shape != W_key_arr.shape:
            raise ValueError(
                f"Expected W_q of shape {W_key_arr.shape}, got {W_q_arr.shape}"
            )
        d_k = W_q_arr.shape[1]
        Q_h = X_arr @ W_q_arr  # (seq_len, d_k)
        scores = (Q_h @ K.T) / np.sqrt(d_k)  # (seq_len, seq_len)
        weights = _softmax(scores, axis=-1)
        head_outputs.append(weights @ V)  # (seq_len, d_v)

    # 3. Concatenate heads and project to d_model
    concat_heads = np.concatenate(head_outputs, axis=-1)  # (seq_len, num_heads * d_v)
    if concat_heads.shape[1] != W_out_arr.shape[0]:
        raise ValueError(
            f"W_out input dim ({W_out_arr.shape[0]}) does not match "
            f"num_heads * d_v ({concat_heads.shape[1]})."
        )

    output = concat_heads @ W_out_arr  # (seq_len, d_model)
    return np.round(output, 4)