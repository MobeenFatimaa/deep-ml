import numpy as np


def _apply_rope_2d(x, positions, base=10000.0):
    """
    Apply RoPE to x of shape (..., d_r) with positions of shape (...) or scalar/1D.
    Pairs (2m, 2m+1) are rotated by angle pos * base^(-2m / d_r).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    d_r = x_arr.shape[-1]
    if d_r == 0:
        return x_arr.copy()

    half = d_r // 2
    m = np.arange(half, dtype=np.float64)
    inv_freq = float(base) ** (-2.0 * m / float(d_r))  # (half,)

    pos_arr = np.asarray(positions, dtype=np.float64)
    # Broadcast angles to match leading dims of x_arr and trailing `half`
    angles = pos_arr[..., None] * inv_freq  # (..., half)

    cos = np.cos(angles)
    sin = np.sin(angles)

    x_even = x_arr[..., 0::2]
    x_odd = x_arr[..., 1::2]

    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos

    out = np.empty_like(x_arr, dtype=np.float64)
    out[..., 0::2] = out_even
    out[..., 1::2] = out_odd
    return out


def _softmax(logits, axis=-1):
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def mla_forward(h, W, n_heads, base=10000.0):
    """Return (u, c_kv, k_rope) for the whole sequence h of shape (T, d)."""
    h_arr = np.asarray(h, dtype=np.float64)
    T, d = h_arr.shape

    DKV = np.asarray(W["DKV"], dtype=np.float64)  # (d_c, d)
    UK = np.asarray(W["UK"], dtype=np.float64)    # (n_h * d_h, d_c)
    UV = np.asarray(W["UV"], dtype=np.float64)    # (n_h * d_h, d_c)
    KR = np.asarray(W["KR"], dtype=np.float64)    # (d_r, d)
    DQ = np.asarray(W["DQ"], dtype=np.float64)    # (d_cq, d)
    UQ = np.asarray(W["UQ"], dtype=np.float64)    # (n_h * d_h, d_cq)
    QR = np.asarray(W["QR"], dtype=np.float64)    # (n_h * d_r, d_cq)
    WO = np.asarray(W["O"], dtype=np.float64)     # (d, n_h * d_h)

    d_h = UK.shape[0] // n_heads
    d_r = KR.shape[0]

    # Latents and unrotated / rotated rotary keys for all tokens t = 0..T-1
    c_kv = h_arr @ DKV.T          # (T, d_c)
    k_rope_raw = h_arr @ KR.T     # (T, d_r)
    positions = np.arange(T, dtype=np.float64)
    k_rope = _apply_rope_2d(k_rope_raw, positions, base=base)  # (T, d_r)

    # Queries: content and rotary parts per head
    c_q = h_arr @ DQ.T                          # (T, d_cq)
    q_c = (c_q @ UQ.T).reshape(T, n_heads, d_h)  # (T, n_h, d_h)
    q_r_raw = (c_q @ QR.T).reshape(T, n_heads, d_r)  # (T, n_h, d_r)

    # Apply RoPE per head: positions has shape (T,), broadcast to (T, n_heads, d_r)
    q_r = _apply_rope_2d(q_r_raw, positions[:, None], base=base)  # (T, n_h, d_r)

    # Rebuild full K_C and V_C from latent c_kv for all positions j = 0..T-1
    k_c = (c_kv @ UK.T).reshape(T, n_heads, d_h)  # (T, n_h, d_h)
    v_c = (c_kv @ UV.T).reshape(T, n_heads, d_h)  # (T, n_h, d_h)

    # Attention scores: for query at t and key at j,
    # score[t, h_idx, j] = (q_c[t, h_idx] . k_c[j, h_idx] + q_r[t, h_idx] . k_rope[j]) / sqrt(d_h + d_r)
    scale = np.sqrt(float(d_h + d_r))
    content_scores = np.einsum("thd,jhd->thj", q_c, k_c)    # (T, n_h, T)
    rotary_scores = np.einsum("thr,jr->thj", q_r, k_rope)    # (T, n_h, T)
    scores = (content_scores + rotary_scores) / scale        # (T, n_h, T)

    # Causal mask: allow j <= t, mask j > t with -inf
    causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)  # True where j > t
    scores = np.where(causal_mask[:, None, :], -np.inf, scores)

    attn_weights = _softmax(scores, axis=-1)  # (T, n_h, T)

    # Weighted sum of values v_c[j, h_idx, d_h]
    o = np.einsum("thj,jhd->thd", attn_weights, v_c)  # (T, n_h, d_h)
    o_flat = o.reshape(T, n_heads * d_h)               # (T, n_h * d_h)
    u = o_flat @ WO.T                                 # (T, d)

    return u, c_kv, k_rope


def mla_decode_step(h_t, pos, c_kv_cache, k_rope_cache, W, n_heads, base=10000.0):
    """Return (u_t, c_kv_cache, k_rope_cache) after attending from position pos using only the caches."""
    h_vec = np.asarray(h_t, dtype=np.float64)  # (d,)
    pos_idx = int(pos)

    prev_c_kv = np.asarray(c_kv_cache, dtype=np.float64)      # (pos, d_c)
    prev_k_rope = np.asarray(k_rope_cache, dtype=np.float64)  # (pos, d_r)

    DKV = np.asarray(W["DKV"], dtype=np.float64)  # (d_c, d)
    UK = np.asarray(W["UK"], dtype=np.float64)    # (n_h * d_h, d_c)
    UV = np.asarray(W["UV"], dtype=np.float64)    # (n_h * d_h, d_c)
    KR = np.asarray(W["KR"], dtype=np.float64)    # (d_r, d)
    DQ = np.asarray(W["DQ"], dtype=np.float64)    # (d_cq, d)
    UQ = np.asarray(W["UQ"], dtype=np.float64)    # (n_h * d_h, d_cq)
    QR = np.asarray(W["QR"], dtype=np.float64)    # (n_h * d_r, d_cq)
    WO = np.asarray(W["O"], dtype=np.float64)     # (d, n_h * d_h)

    d_h = UK.shape[0] // n_heads
    d_r = KR.shape[0]

    # Compute current token's latent and rotated rotary key
    c_kv_t = h_vec @ DKV.T                     # (d_c,)
    k_rope_t_raw = h_vec @ KR.T                # (d_r,)
    k_rope_t = _apply_rope_2d(k_rope_t_raw, np.array(pos_idx, dtype=np.float64), base=base)  # (d_r,)

    # Extend caches without mutating inputs
    new_c_kv_cache = np.vstack([prev_c_kv, c_kv_t[None, :]])        # (pos + 1, d_c)
    new_k_rope_cache = np.vstack([prev_k_rope, k_rope_t[None, :]])  # (pos + 1, d_r)

    # Current token's query (content + rotary rotated at `pos_idx`)
    c_q_t = h_vec @ DQ.T                                  # (d_cq,)
    q_c_t = (c_q_t @ UQ.T).reshape(n_heads, d_h)          # (n_h, d_h)
    q_r_t_raw = (c_q_t @ QR.T).reshape(n_heads, d_r)      # (n_h, d_r)
    q_r_t = _apply_rope_2d(q_r_t_raw, np.array(pos_idx, dtype=np.float64), base=base)  # (n_h, d_r)

    # Rebuild keys and values for all cached tokens j = 0..pos from `new_c_kv_cache` alone
    S = new_c_kv_cache.shape[0]  # pos + 1
    k_c_all = (new_c_kv_cache @ UK.T).reshape(S, n_heads, d_h)  # (S, n_h, d_h)
    v_c_all = (new_c_kv_cache @ UV.T).reshape(S, n_heads, d_h)  # (S, n_h, d_h)

    scale = np.sqrt(float(d_h + d_r))
    content_scores = np.einsum("hd,jhd->hj", q_c_t, k_c_all)       # (n_h, S)
    rotary_scores = np.einsum("hr,jr->hj", q_r_t, new_k_rope_cache)  # (n_h, S)
    scores = (content_scores + rotary_scores) / scale              # (n_h, S)

    weights = _softmax(scores, axis=-1)  # (n_h, S)
    o_t = np.einsum("hj,jhd->hd", weights, v_c_all)  # (n_h, d_h)
    u_t = o_t.reshape(n_heads * d_h) @ WO.T          # (d,)

    return u_t, new_c_kv_cache, new_k_rope_cache