import math
import numpy as np


def _round_nested(arr: np.ndarray, decimals: int = 4):
    a = np.asarray(arr, dtype=float)
    if a.ndim == 0:
        return round(float(a), decimals)
    return [_round_nested(item, decimals) for item in a]


def muonclip_qk_clip(
    W_q,
    W_k,
    x,
    t: float = 100.0,
    alpha: float = 0.5,
):
    """
    Apply MuonClip qk-clip rescaling to query and key projection weights.

    Args:
        W_q: Query projection weights, shape (d_model, d_head)
        W_k: Key projection weights, shape (d_model, d_head)
        x: Input activations, shape (batch, seq, d_model)
        t: Maximum allowed scaled QK attention score threshold
        alpha: Split factor between W_q and W_k rescaling in [0, 1]

    Returns:
        Tuple (W_q_out, W_k_out, clipped, max_score_post) with floats rounded
        to 4 decimal places.
    """
    x_arr = np.asarray(x, dtype=float)
    Wq_arr = np.asarray(W_q, dtype=float)
    Wk_arr = np.asarray(W_k, dtype=float)

    d_head = Wq_arr.shape[-1]
    scale = 1.0 / math.sqrt(d_head)

    Q = x_arr @ Wq_arr
    K = x_arr @ Wk_arr
    scores = (Q @ np.swapaxes(K, -1, -2)) * scale
    max_score_pre = float(np.max(scores))

    clipped = bool(max_score_pre > t)
    if clipped:
        eta = t / max_score_pre
        Wq_out = Wq_arr * (eta ** alpha)
        Wk_out = Wk_arr * (eta ** (1.0 - alpha))
        Q_post = x_arr @ Wq_out
        K_post = x_arr @ Wk_out
        max_score_post = float(np.max((Q_post @ np.swapaxes(K_post, -1, -2)) * scale))
    else:
        Wq_out = Wq_arr
        Wk_out = Wk_arr
        max_score_post = max_score_pre

    return (
        _round_nested(Wq_out, 4),
        _round_nested(Wk_out, 4),
        clipped,
        round(max_score_post, 4),
    )