import numpy as np


def _attend_positions(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    window: int,
    start_pos: int,
    min_key: int,
) -> np.ndarray:
    """Compute attention for query indices start_pos..T-1 with key lower bound min_key."""
    T, d_head = Q.shape
    scale = np.sqrt(float(d_head))
    out_rows = T - start_pos
    out = np.zeros((out_rows, d_head), dtype=np.float64)

    for idx, i in enumerate(range(start_pos, T)):
        lo = max(min_key, i - window + 1)
        if lo > i:
            continue
        scores = (Q[i] @ K[lo : i + 1].T) / scale
        shifted = scores - np.max(scores)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)
        out[idx] = probs @ V[lo : i + 1]

    return out


def swa_attention(x, Wq, Wk, Wv, window):
    """Exact sliding-window attention outputs, shape (T, d_head)."""
    x_arr = np.asarray(x, dtype=np.float64)
    Q = x_arr @ np.asarray(Wq, dtype=np.float64)
    K = x_arr @ np.asarray(Wk, dtype=np.float64)
    V = x_arr @ np.asarray(Wv, dtype=np.float64)
    return _attend_positions(Q, K, V, window=window, start_pos=0, min_key=0)


def bounded_replay(x, Wq, Wk, Wv, window, s):
    """Outputs for positions >= s with keys restricted to >= s, shape (T - s, d_head)."""
    x_arr = np.asarray(x, dtype=np.float64)
    Q = x_arr @ np.asarray(Wq, dtype=np.float64)
    K = x_arr @ np.asarray(Wk, dtype=np.float64)
    V = x_arr @ np.asarray(Wv, dtype=np.float64)
    return _attend_positions(Q, K, V, window=window, start_pos=s, min_key=s)


def replay_error(x, Wq, Wk, Wv, window, s):
    """Per-position max abs error of the bounded replay against the exact outputs."""
    exact = swa_attention(x, Wq, Wk, Wv, window)
    replayed = bounded_replay(x, Wq, Wk, Wv, window, s)

    exact_slice = exact[s:]
    max_abs_error = [
        round(float(np.max(np.abs(exact_slice[k] - replayed[k]))), 6)
        for k in range(replayed.shape[0])
    ]
    exact_from = int(s + window - 1)

    return {
        "max_abs_error": max_abs_error,
        "exact_from": exact_from,
    }