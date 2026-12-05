import numpy as np


def _softmax(scores: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along the given axis."""
    shifted = scores - np.max(scores, axis=axis, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid activation."""
    pos_mask = x >= 0
    neg_mask = ~pos_mask
    out = np.empty_like(x, dtype=np.float64)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))
    exp_x = np.exp(x[neg_mask])
    out[neg_mask] = exp_x / (1.0 + exp_x)
    return out


def gated_attention(
    X: np.ndarray,
    W_q: np.ndarray,
    W_k: np.ndarray,
    W_v: np.ndarray,
    W_g: np.ndarray
) -> np.ndarray:
    """
    Compute Gated Attention output.

    Args:
        X: Input tensor of shape (seq_len, d_model)
        W_q: Query projection of shape (d_model, d_k)
        W_k: Key projection of shape (d_model, d_k)
        W_v: Value projection of shape (d_model, d_v)
        W_g: Gate projection of shape (d_model, d_v)

    Returns:
        Gated attention output of shape (seq_len, d_v), rounded to 4 decimal places
    """
    X_arr = np.asarray(X, dtype=np.float64)
    W_q_arr = np.asarray(W_q, dtype=np.float64)
    W_k_arr = np.asarray(W_k, dtype=np.float64)
    W_v_arr = np.asarray(W_v, dtype=np.float64)
    W_g_arr = np.asarray(W_g, dtype=np.float64)

    Q = X_arr @ W_q_arr
    K = X_arr @ W_k_arr
    V = X_arr @ W_v_arr

    d_k = float(K.shape[-1])
    scores = (Q @ K.T) / np.sqrt(d_k)
    attn_weights = _softmax(scores, axis=-1)
    attn_output = attn_weights @ V

    gate = _sigmoid(X_arr @ W_g_arr)
    gated_output = attn_output * gate

    return np.round(gated_output, 4)