import numpy as np


def _silu(x):
    x = np.clip(x, -500.0, 500.0)
    return x / (1.0 + np.exp(-x))


def _layer_norm_no_affine(h, eps=1e-6):
    """Normalize each row over its last axis using population variance (ddof=0)."""
    if h.shape[0] == 0:
        return h.copy()
    mean = np.mean(h, axis=-1, keepdims=True)
    var = np.var(h, axis=-1, keepdims=True, ddof=0)
    return (h - mean) / np.sqrt(var + eps)


def _rmsnorm_per_head(x_heads, scale, eps=1e-6):
    """
    x_heads: shape (N, n_heads, d_h)
    scale: shape (d_h,)
    """
    if x_heads.shape[0] == 0:
        return x_heads.copy()
    mean_sq = np.mean(x_heads ** 2, axis=-1, keepdims=True)
    return (x_heads / np.sqrt(mean_sq + eps)) * scale[None, None, :]


def _softmax(logits, axis=-1):
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def _prepare_stream(tokens, y_silu, sp, n_heads, d_h, H, qk_norm, eps):
    """
    Compute pre-attention modulated tokens, per-head Q/K/V, and post-attention
    modulation parameters (gamma, delta, eps_mod, zeta, mlp, W_o, b_o) for one stream.
    """
    h = np.asarray(tokens, dtype=np.float64)
    N = h.shape[0]

    W_mod = np.asarray(sp["W_mod"], dtype=np.float64)
    b_mod = np.asarray(sp["b_mod"], dtype=np.float64)
    W_qkv = np.asarray(sp["W_qkv"], dtype=np.float64)
    b_qkv = np.asarray(sp["b_qkv"], dtype=np.float64)
    W_o = np.asarray(sp["W_o"], dtype=np.float64)
    b_o = np.asarray(sp["b_o"], dtype=np.float64)
    mlp = sp["mlp"]

    mod_vec = y_silu @ W_mod + b_mod  # (6 * H,)
    alpha = mod_vec[0:H]
    beta = mod_vec[H : 2 * H]
    gamma = mod_vec[2 * H : 3 * H]
    delta = mod_vec[3 * H : 4 * H]
    eps_mod = mod_vec[4 * H : 5 * H]
    zeta = mod_vec[5 * H : 6 * H]

    if N == 0:
        empty_qkv = np.empty((0, n_heads, d_h), dtype=np.float64)
        return {
            "h": h,
            "q": empty_qkv,
            "k": empty_qkv,
            "v": empty_qkv,
            "gamma": gamma,
            "delta": delta,
            "eps_mod": eps_mod,
            "zeta": zeta,
            "W_o": W_o,
            "b_o": b_o,
            "mlp": mlp,
        }

    h_norm = _layer_norm_no_affine(h, eps=eps)
    h_hat = h_norm * alpha[None, :] + beta[None, :]

    qkv = h_hat @ W_qkv + b_qkv[None, :]  # (N, 3 * H)
    q_raw = qkv[:, 0:H].reshape(N, n_heads, d_h)
    k_raw = qkv[:, H : 2 * H].reshape(N, n_heads, d_h)
    v_heads = qkv[:, 2 * H : 3 * H].reshape(N, n_heads, d_h)

    if qk_norm:
        q_scale = np.asarray(sp["q_scale"], dtype=np.float64)
        k_scale = np.asarray(sp["k_scale"], dtype=np.float64)
        q_heads = _rmsnorm_per_head(q_raw, q_scale, eps=eps)
        k_heads = _rmsnorm_per_head(k_raw, k_scale, eps=eps)
    else:
        q_heads = q_raw
        k_heads = k_raw

    return {
        "h": h,
        "q": q_heads,
        "k": k_heads,
        "v": v_heads,
        "gamma": gamma,
        "delta": delta,
        "eps_mod": eps_mod,
        "zeta": zeta,
        "W_o": W_o,
        "b_o": b_o,
        "mlp": mlp,
    }


def _finalize_stream(stream_data, attn_rows, eps):
    """Apply output projection, gated residual attention, and gated modulated MLP."""
    h = stream_data["h"]
    N, H = h.shape
    if N == 0:
        return np.empty((0, H), dtype=np.float64)

    gamma = stream_data["gamma"]
    delta = stream_data["delta"]
    eps_mod = stream_data["eps_mod"]
    zeta = stream_data["zeta"]
    W_o = stream_data["W_o"]
    b_o = stream_data["b_o"]
    mlp = stream_data["mlp"]

    o = attn_rows @ W_o + b_o[None, :]
    h1 = h + gamma[None, :] * o

    mlp_in = _layer_norm_no_affine(h1, eps=eps) * delta[None, :] + eps_mod[None, :]
    mlp_out = np.asarray(mlp(mlp_in), dtype=np.float64)
    return h1 + zeta[None, :] * mlp_out


def mmdit_block(c, x, y, params, n_heads, qk_norm=False, eps=1e-6):
    """Return (c_out, x_out) of one MM-DiT block with joint attention over text and image tokens."""
    c_arr = np.asarray(c, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    eps = float(eps)

    H = c_arr.shape[1] if c_arr.ndim == 2 and c_arr.shape[1] > 0 else x_arr.shape[1]
    d_h = H // n_heads
    y_silu = _silu(y_arr)

    c_data = _prepare_stream(c_arr, y_silu, params["c"], n_heads, d_h, H, qk_norm, eps)
    x_data = _prepare_stream(x_arr, y_silu, params["x"], n_heads, d_h, H, qk_norm, eps)

    N_c = c_data["h"].shape[0]
    N_total = N_c + x_data["h"].shape[0]

    if N_total == 0:
        return (
            np.empty((0, H), dtype=np.float64),
            np.empty((0, H), dtype=np.float64),
        )

    # Concatenate text (c) first, then image (x) along sequence axis -> (N_total, n_heads, d_h)
    Q = np.concatenate([c_data["q"], x_data["q"]], axis=0)
    K = np.concatenate([c_data["k"], x_data["k"]], axis=0)
    V = np.concatenate([c_data["v"], x_data["v"]], axis=0)

    # logits[head, i, j] = sum_d Q[i, head, d] * K[j, head, d] / sqrt(d_h)
    scale = np.sqrt(float(d_h))
    logits = np.einsum("ihd,jhd->hij", Q, K) / scale
    weights = _softmax(logits, axis=-1)  # (n_heads, N_total, N_total)

    # attn_heads[i, head, d] = sum_j weights[head, i, j] * V[j, head, d]
    attn_heads = np.einsum("hij,jhd->ihd", weights, V)
    attn_concat = attn_heads.reshape(N_total, H)

    c_attn = attn_concat[:N_c]
    x_attn = attn_concat[N_c:]

    c_out = _finalize_stream(c_data, c_attn, eps=eps)
    x_out = _finalize_stream(x_data, x_attn, eps=eps)
    return c_out, x_out