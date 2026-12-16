import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    pos_mask = x >= 0
    out = np.empty_like(x, dtype=np.float64)

    out[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))

    exp_x = np.exp(x[~pos_mask])
    out[~pos_mask] = exp_x / (1.0 + exp_x)

    return out


def _rms_norm(x: np.ndarray, eps: float) -> np.ndarray:
    """RMS normalization without learned scale along the last dimension."""
    mean_sq = np.mean(x**2, axis=-1, keepdims=True)
    return x / np.sqrt(mean_sq + eps)


def engram_context_gating(
    h: np.ndarray,
    e: np.ndarray,
    W_K: np.ndarray,
    W_V: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Implement Engram context-aware gating mechanism.

    Args:
        h: Hidden states of shape (T, d)
        e: Retrieved memory embeddings of shape (T, d_mem)
        W_K: Key projection matrix of shape (d_mem, d)
        W_V: Value projection matrix of shape (d_mem, d)
        eps: Small constant for numerical stability in RMSNorm

    Returns:
        Gated output of shape (T, d)
    """
    h_arr = np.asarray(h, dtype=np.float64)
    e_arr = np.asarray(e, dtype=np.float64)
    wk_arr = np.asarray(W_K, dtype=np.float64)
    wv_arr = np.asarray(W_V, dtype=np.float64)

    d = h_arr.shape[-1]

    # Project memory embeddings to keys and values: shape (T, d)
    k = e_arr @ wk_arr
    v = e_arr @ wv_arr

    # RMS-normalize hidden state and key
    h_norm = _rms_norm(h_arr, eps)
    k_norm = _rms_norm(k, eps)

    # Scalar gate per position t: shape (T, 1)
    dot = np.sum(h_norm * k_norm, axis=-1, keepdims=True)
    alpha = _sigmoid(dot / np.sqrt(d))

    # Gated output: shape (T, d)
    return alpha * v


if __name__ == "__main__":
    h = np.array([[1.0, 2.0, 3.0, 4.0]])
    e = np.array([[0.5, 0.5, 0.5]])
    W_K = np.array([
        [0.1, 0.2, 0.3, 0.4],
        [0.1, 0.2, 0.3, 0.4],
        [0.1, 0.2, 0.3, 0.4],
    ])
    W_V = np.array([
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
    ])
    y = engram_context_gating(h, e, W_K, W_V)
    print(np.round(y, 4))