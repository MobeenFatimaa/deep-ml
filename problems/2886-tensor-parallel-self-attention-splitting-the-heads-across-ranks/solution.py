import numpy as np


def _validate_tp_config(W_q, W_k, W_v, W_o, num_heads, tp):
    H = int(num_heads)
    tp_deg = int(tp)
    if H < 1:
        raise ValueError("num_heads must be >= 1")
    if tp_deg < 1 or tp_deg > H or H % tp_deg != 0:
        raise ValueError("tp must be between 1 and num_heads and divide num_heads")

    q_arr = np.asarray(W_q, dtype=float)
    k_arr = np.asarray(W_k, dtype=float)
    v_arr = np.asarray(W_v, dtype=float)
    o_arr = np.asarray(W_o, dtype=float)

    if q_arr.ndim != 2 or k_arr.ndim != 2 or v_arr.ndim != 2 or o_arr.ndim != 2:
        raise ValueError("W_q, W_k, W_v, and W_o must all be 2-D arrays")

    d, width = q_arr.shape
    if width % H != 0:
        raise ValueError("width of W_q must be a multiple of num_heads")
    if k_arr.shape != (d, width) or v_arr.shape != (d, width):
        raise ValueError("W_k and W_v must have the same shape as W_q")
    if o_arr.shape[0] != width:
        raise ValueError("W_o row count must match W_q column count")

    return q_arr, k_arr, v_arr, o_arr, H, tp_deg, width // H


def shard_attention_weights(W_q, W_k, W_v, W_o, num_heads, tp):
    """List of tp dicts {"W_q", "W_k", "W_v", "W_o"}: column blocks of the projections, row block of W_o."""
    q_arr, k_arr, v_arr, o_arr, H, tp_deg, head_dim = _validate_tp_config(
        W_q, W_k, W_v, W_o, num_heads, tp
    )
    heads_per_rank = H // tp_deg
    width_per_rank = heads_per_rank * head_dim

    shards = []
    for r in range(tp_deg):
        col_start = r * width_per_rank
        col_end = (r + 1) * width_per_rank
        shards.append({
            "W_q": q_arr[:, col_start:col_end].copy(),
            "W_k": k_arr[:, col_start:col_end].copy(),
            "W_v": v_arr[:, col_start:col_end].copy(),
            "W_o": o_arr[col_start:col_end, :].copy(),
        })
    return shards


def _softmax_rows(scores):
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    sums = np.sum(exp_scores, axis=-1, keepdims=True)
    return np.divide(exp_scores, sums, out=np.zeros_like(exp_scores), where=sums > 0.0)


def rank_attention(X, shard, heads_on_rank, causal=True):
    """One rank's partial output (T, d_out): attention for its own heads, then its rows of W_o."""
    X_arr = np.asarray(X, dtype=float)
    W_q = np.asarray(shard["W_q"], dtype=float)
    W_k = np.asarray(shard["W_k"], dtype=float)
    W_v = np.asarray(shard["W_v"], dtype=float)
    W_o = np.asarray(shard["W_o"], dtype=float)

    h_count = int(heads_on_rank)
    if h_count < 1 or W_q.shape[1] % h_count != 0:
        raise ValueError("heads_on_rank must be positive and divide shard projection width")

    T = X_arr.shape[0]
    head_dim = W_q.shape[1] // h_count

    Q = X_arr @ W_q
    K = X_arr @ W_k
    V = X_arr @ W_v

    if causal:
        # Upper triangle above diagonal is masked out (-inf).
        mask = np.triu(np.full((T, T), -np.inf, dtype=float), k=1)
    else:
        mask = 0.0

    head_outputs = []
    scale = np.sqrt(float(head_dim))
    for h in range(h_count):
        s = h * head_dim
        e = (h + 1) * head_dim
        scores = (Q[:, s:e] @ K[:, s:e].T) / scale + mask
        probs = _softmax_rows(scores)
        head_outputs.append(probs @ V[:, s:e])

    concat_out = np.concatenate(head_outputs, axis=1)
    return concat_out @ W_o


def tp_attention(X, W_q, W_k, W_v, W_o, num_heads, tp, causal=True):
    """Run every rank and all-reduce. Returns {"partials": [...], "output": (T, d_out)}."""
    shards = shard_attention_weights(W_q, W_k, W_v, W_o, num_heads, tp)
    heads_on_rank = int(num_heads) // int(tp)

    partials = [rank_attention(X, shard, heads_on_rank, causal=causal) for shard in shards]
    output = np.sum(np.stack(partials, axis=0), axis=0)
    return {"partials": partials, "output": output}