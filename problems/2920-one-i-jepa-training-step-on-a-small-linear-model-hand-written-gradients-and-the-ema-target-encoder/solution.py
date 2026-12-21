import numpy as np


def _validate_and_flatten(X, context_idx, target_blocks):
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array of shape (N, F).")

    ctx_list = list(context_idx)
    if len(ctx_list) == 0:
        raise ValueError("context_idx must not be empty.")

    blocks_list = list(target_blocks)
    if len(blocks_list) == 0:
        raise ValueError("target_blocks must not be empty.")

    ctx_set = set(ctx_list)
    pair_idx = []
    for block in blocks_list:
        block_list = list(block)
        if len(block_list) == 0:
            raise ValueError("Each target block must be non-empty.")
        overlap = ctx_set.intersection(block_list)
        if overlap:
            raise ValueError(
                f"target_blocks contains context indices: {sorted(overlap)}"
            )
        pair_idx.extend(block_list)

    return X_arr, np.asarray(ctx_list, dtype=int), np.asarray(pair_idx, dtype=int), len(blocks_list)


def _forward_cache(X, context_idx, target_blocks, pos, params, target_W):
    X_arr, ctx_idx, pair_idx, num_blocks = _validate_and_flatten(
        X, context_idx, target_blocks
    )
    pos_arr = np.asarray(pos, dtype=float)
    W = np.asarray(params["W"], dtype=float)
    U = np.asarray(params["U"], dtype=float)
    V = np.asarray(params["V"], dtype=float)
    m = np.asarray(params["m"], dtype=float)
    target_W_arr = np.asarray(target_W, dtype=float)

    x_bar = X_arr[ctx_idx].mean(axis=0)
    c = x_bar @ W
    target_patches = (X_arr @ target_W_arr)[pair_idx]

    H_rows = (c @ U) + m + pos_arr[pair_idx]
    preds = H_rows @ V
    diff = preds - target_patches

    return {
        "num_blocks": num_blocks,
        "x_bar": x_bar,
        "c": c,
        "U": U,
        "V": V,
        "H_rows": H_rows,
        "diff": diff,
    }


def ijepa_loss(X, context_idx, target_blocks, pos, params, target_W):
    """Average over blocks of the summed squared distance between predictions and targets."""
    cache = _forward_cache(X, context_idx, target_blocks, pos, params, target_W)
    diff = cache["diff"]
    return float(np.sum(diff * diff) / cache["num_blocks"])


def ijepa_grads(X, context_idx, target_blocks, pos, params, target_W):
    """Gradients of the loss with respect to W, U, V and m (none for the target encoder)."""
    cache = _forward_cache(X, context_idx, target_blocks, pos, params, target_W)
    scale = 2.0 / cache["num_blocks"]

    G = scale * cache["diff"]
    H_rows = cache["H_rows"]
    U = cache["U"]
    V = cache["V"]
    c = cache["c"]
    x_bar = cache["x_bar"]

    grad_V = H_rows.T @ G
    delta = np.sum(G @ V.T, axis=0)
    grad_m = delta.copy()
    grad_U = np.outer(c, delta)
    grad_W = np.outer(x_bar, delta @ U.T)

    return {
        "W": grad_W,
        "U": grad_U,
        "V": grad_V,
        "m": grad_m,
    }


def ijepa_step(X, context_idx, target_blocks, pos, params, target_W, lr, momentum):
    """Return (loss, new_params, new_target_W) after one gradient step and one EMA update."""
    loss = ijepa_loss(X, context_idx, target_blocks, pos, params, target_W)
    grads = ijepa_grads(X, context_idx, target_blocks, pos, params, target_W)

    lr_val = float(lr)
    tau = float(momentum)

    new_params = {
        key: np.asarray(params[key], dtype=float) - lr_val * grads[key]
        for key in ("W", "U", "V", "m")
    }
    target_W_arr = np.asarray(target_W, dtype=float)
    new_target_W = tau * target_W_arr + (1.0 - tau) * new_params["W"]

    return loss, new_params, new_target_W