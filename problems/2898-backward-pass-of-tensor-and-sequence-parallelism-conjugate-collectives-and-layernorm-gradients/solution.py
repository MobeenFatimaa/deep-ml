import numpy as np


def gelu_grad(z):
    """Derivative of the tanh form of GELU, element by element."""
    z_arr = np.asarray(z, dtype=float)
    sqrt_2_over_pi = np.sqrt(2.0 / np.pi)
    coeff = 0.044715

    u = sqrt_2_over_pi * (z_arr + coeff * np.power(z_arr, 3))
    tanh_u = np.tanh(u)
    sech2_u = 1.0 - np.square(tanh_u)
    du_dz = sqrt_2_over_pi * (1.0 + 3.0 * coeff * np.square(z_arr))

    return 0.5 * (1.0 + tanh_u) + 0.5 * z_arr * sech2_u * du_dz


def layer_norm_backward(dn, x, gamma, eps=1e-5):
    """Return (dx, dgamma, dbeta) for LayerNorm over the last axis."""
    dn_arr = np.asarray(dn, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    gamma_arr = np.asarray(gamma, dtype=float)

    if dn_arr.shape != x_arr.shape:
        raise ValueError("dn and x must have the same shape.")
    if x_arr.ndim < 1:
        raise ValueError("x must have at least one dimension (hidden dimension last).")

    h = x_arr.shape[-1]
    if gamma_arr.shape != (h,):
        raise ValueError(f"gamma must have shape ({h},), got {gamma_arr.shape}.")

    mean = np.mean(x_arr, axis=-1, keepdims=True)
    var = np.mean(np.square(x_arr - mean), axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x_arr - mean) * inv_std

    q = dn_arr * gamma_arr
    mean_q = np.mean(q, axis=-1, keepdims=True)
    mean_q_xhat = np.mean(q * x_hat, axis=-1, keepdims=True)
    dx = inv_std * (q - mean_q - x_hat * mean_q_xhat)

    sum_axes = tuple(range(x_arr.ndim - 1))
    dgamma = np.sum(dn_arr * x_hat, axis=sum_axes)
    dbeta = np.sum(dn_arr, axis=sum_axes)

    return dx, dgamma, dbeta


def _all_gather_seq(pieces: list[np.ndarray]) -> list[np.ndarray]:
    gathered = np.concatenate(pieces, axis=1)
    return [gathered.copy() for _ in pieces]


def _reduce_scatter_seq(arrays: list[np.ndarray], tp: int) -> list[np.ndarray]:
    total = np.sum(np.stack(arrays, axis=0), axis=0)
    s = total.shape[1]
    step = s // tp
    return [total[:, r * step : (r + 1) * step, :].copy() for r in range(tp)]


def _all_reduce_sum(arrays: list[np.ndarray]) -> list[np.ndarray]:
    total = np.sum(np.stack(arrays, axis=0), axis=0)
    return [total.copy() for _ in arrays]


def _layer_norm_forward(x_arr: np.ndarray, gamma_arr: np.ndarray, beta_arr: np.ndarray, eps: float) -> np.ndarray:
    mean = np.mean(x_arr, axis=-1, keepdims=True)
    var = np.mean(np.square(x_arr - mean), axis=-1, keepdims=True)
    x_hat = (x_arr - mean) / np.sqrt(var + eps)
    return gamma_arr * x_hat + beta_arr


def _gelu_forward(z_arr: np.ndarray) -> np.ndarray:
    u = np.sqrt(2.0 / np.pi) * (z_arr + 0.044715 * np.power(z_arr, 3))
    return 0.5 * z_arr * (1.0 + np.tanh(u))


def tp_sp_backward(x, gamma, beta, W1, W2, dy_ranks, tp, sequence_parallel=True, eps=1e-5):
    """Backward pass of LayerNorm, column-linear, GELU, row-linear over tp ranks. Returns a dict of per-rank lists."""
    if isinstance(tp, bool) or not isinstance(tp, int) or tp < 1:
        raise ValueError("tp must be an integer >= 1.")

    x_arr = np.asarray(x, dtype=float)
    gamma_arr = np.asarray(gamma, dtype=float)
    beta_arr = np.asarray(beta, dtype=float)
    W1_arr = np.asarray(W1, dtype=float)
    W2_arr = np.asarray(W2, dtype=float)

    if x_arr.ndim != 3:
        raise ValueError("x must have 3 dimensions (b, s, h).")
    b, s, h = x_arr.shape

    if W1_arr.ndim != 2 or W1_arr.shape[0] != h:
        raise ValueError("W1 must have shape (h, m).")
    m = W1_arr.shape[1]

    if W2_arr.shape != (m, h):
        raise ValueError("W2 must have shape (m, h).")
    if gamma_arr.shape != (h,) or beta_arr.shape != (h,):
        raise ValueError("gamma and beta must have shape (h,).")

    if m % tp != 0:
        raise ValueError("tp must divide m.")
    if sequence_parallel and (s % tp != 0):
        raise ValueError("With sequence_parallel=True, tp must divide s.")

    if not isinstance(dy_ranks, (list, tuple)) or len(dy_ranks) != tp:
        raise ValueError("dy_ranks must be a list/tuple of length tp.")

    expected_dy_shape = (b, s // tp, h) if sequence_parallel else (b, s, h)
    dy_arrays: list[np.ndarray] = []
    for r in range(tp):
        arr = np.asarray(dy_ranks[r], dtype=float)
        if arr.shape != expected_dy_shape:
            raise ValueError(f"dy_ranks[{r}] must have shape {expected_dy_shape}, got {arr.shape}.")
        dy_arrays.append(arr)

    m_per_rank = m // tp
    s_per_rank = s // tp
    collectives: list[str] = []

    # Recompute forward pass per rank (not logged to backward collectives)
    n_ranks: list[np.ndarray] = []
    z_ranks: list[np.ndarray] = []
    a_ranks: list[np.ndarray] = []
    W1_shards: list[np.ndarray] = []
    W2_shards: list[np.ndarray] = []

    if sequence_parallel:
        x_slices = [x_arr[:, r * s_per_rank : (r + 1) * s_per_rank, :] for r in range(tp)]
        ln_slices = [_layer_norm_forward(x_slices[r], gamma_arr, beta_arr, eps) for r in range(tp)]
        n_ranks = _all_gather_seq(ln_slices)
    else:
        n_full = _layer_norm_forward(x_arr, gamma_arr, beta_arr, eps)
        n_ranks = [n_full.copy() for _ in range(tp)]

    for r in range(tp):
        w1_shard = W1_arr[:, r * m_per_rank : (r + 1) * m_per_rank]
        w2_shard = W2_arr[r * m_per_rank : (r + 1) * m_per_rank, :]
        W1_shards.append(w1_shard)
        W2_shards.append(w2_shard)

        z_shard = n_ranks[r] @ w1_shard
        a_shard = _gelu_forward(z_shard)
        z_ranks.append(z_shard)
        a_ranks.append(a_shard)

    # Backward pass
    if sequence_parallel:
        collectives.append("all-gather")
        g_ranks = _all_gather_seq(dy_arrays)
    else:
        g_ranks = [arr.copy() for arr in dy_arrays]

    dW2_ranks: list[np.ndarray] = []
    dW1_ranks: list[np.ndarray] = []
    partial_dn_ranks: list[np.ndarray] = []

    for r in range(tp):
        g_r = g_ranks[r]
        a_r = a_ranks[r]
        z_r = z_ranks[r]
        n_r = n_ranks[r]
        w1_r = W1_shards[r]
        w2_r = W2_shards[r]

        dW2_r = np.einsum("bsh,bsm->mh", g_r, a_r)
        dz_r = (g_r @ w2_r.T) * gelu_grad(z_r)

        dW1_r = np.einsum("bsh,bsm->hm", n_r, dz_r)
        partial_dn_r = dz_r @ w1_r.T

        dW2_ranks.append(dW2_r)
        dW1_ranks.append(dW1_r)
        partial_dn_ranks.append(partial_dn_r)

    if sequence_parallel:
        collectives.append("reduce-scatter")
        dn_ranks = _reduce_scatter_seq(partial_dn_ranks, tp)

        dx_ranks: list[np.ndarray] = []
        dgamma_local: list[np.ndarray] = []
        dbeta_local: list[np.ndarray] = []

        for r in range(tp):
            x_slice_r = x_arr[:, r * s_per_rank : (r + 1) * s_per_rank, :]
            dx_r, dg_r, db_r = layer_norm_backward(dn_ranks[r], x_slice_r, gamma_arr, eps=eps)
            dx_ranks.append(dx_r)
            dgamma_local.append(dg_r)
            dbeta_local.append(db_r)

        collectives.append("all-reduce")
        dgamma_ranks = _all_reduce_sum(dgamma_local)

        collectives.append("all-reduce")
        dbeta_ranks = _all_reduce_sum(dbeta_local)
    else:
        collectives.append("all-reduce")
        dn_ranks = _all_reduce_sum(partial_dn_ranks)

        dx_ranks = []
        dgamma_ranks = []
        dbeta_ranks = []

        for r in range(tp):
            dx_r, dg_r, db_r = layer_norm_backward(dn_ranks[r], x_arr, gamma_arr, eps=eps)
            dx_ranks.append(dx_r)
            dgamma_ranks.append(dg_r)
            dbeta_ranks.append(db_r)

    return {
        "dx": dx_ranks,
        "dW1": dW1_ranks,
        "dW2": dW2_ranks,
        "dgamma": dgamma_ranks,
        "dbeta": dbeta_ranks,
        "collectives": collectives,
    }