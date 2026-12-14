import numpy as np


def mix_weights(scores):
    """Softmax of a score vector, as an array of shape (k,)."""
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or s.shape[0] < 1:
        raise ValueError("scores must be a non-empty 1-D sequence")
    if np.all(np.isnan(s)) or not np.any(np.isfinite(s)):
        raise ValueError("scores must contain at least one finite value")

    max_finite = np.max(s[np.isfinite(s)])
    shifted = np.where(np.isneginf(s), -np.inf, s - max_finite)
    exp_s = np.where(np.isneginf(shifted), 0.0, np.exp(shifted))
    total = np.sum(exp_s)
    return exp_s / total


def mix_sources(outputs, scores):
    """Weighted sum of the arrays in outputs with softmax(scores) as weights."""
    if not isinstance(outputs, (list, tuple)) or len(outputs) == 0:
        raise ValueError("outputs must be a non-empty sequence of arrays")

    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or len(outputs) != s.shape[0]:
        raise ValueError("outputs and scores must be non-empty sequences of the same length")

    weights = mix_weights(s)
    arrays = [np.asarray(arr, dtype=float) for arr in outputs]
    target_shape = arrays[0].shape
    for arr in arrays[1:]:
        if arr.shape != target_shape:
            raise ValueError("All arrays in outputs must have the same shape")

    acc = np.zeros(target_shape, dtype=float)
    for w, arr in zip(weights, arrays):
        acc = acc + float(w) * arr
    return acc


def blocks_forward(h0, blocks, scores=None):
    """Return [h_0, ..., h_N]; scores=None means the plain residual stream."""
    h_curr = np.asarray(h0, dtype=float)
    if h_curr.ndim != 2:
        raise ValueError(f"h0 must have shape (T, d), got ndim={h_curr.ndim}")

    _, d = h_curr.shape
    block_list = list(blocks)
    n_blocks = len(block_list)

    if scores is not None:
        score_list = list(scores)
        if len(score_list) != n_blocks:
            raise ValueError(
                f"Expected {n_blocks} score vectors for {n_blocks} blocks, got {len(score_list)}"
            )
        for k_idx, sc in enumerate(score_list, start=1):
            sc_arr = np.asarray(sc, dtype=float)
            if sc_arr.ndim != 1 or sc_arr.shape[0] != k_idx:
                raise ValueError(
                    f"Block {k_idx} expects {k_idx} scores, got shape {sc_arr.shape}"
                )
    else:
        score_list = None

    history = [np.array(h_curr, dtype=float, copy=True)]

    for k in range(1, n_blocks + 1):
        blk = block_list[k - 1]
        w_mat = np.asarray(blk["W"], dtype=float)
        b_vec = np.asarray(blk["b"], dtype=float)
        if w_mat.shape != (d, d):
            raise ValueError(f"Block {k} W must have shape ({d}, {d}), got {w_mat.shape}")
        if b_vec.shape != (d,):
            raise ValueError(f"Block {k} b must have shape ({d},), got {b_vec.shape}")

        if score_list is None:
            u_k = np.zeros_like(history[0], dtype=float)
            for prev_h in history:
                u_k = u_k + prev_h
        else:
            u_k = mix_sources(history, score_list[k - 1])

        h_next = np.tanh(u_k @ w_mat + b_vec)
        history.append(h_next)

    return history