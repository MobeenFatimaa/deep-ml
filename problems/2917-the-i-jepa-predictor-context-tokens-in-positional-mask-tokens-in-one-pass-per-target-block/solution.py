import numpy as np


def _validate_positions(context_tokens, context_positions, target_positions):
    context_arr = np.asarray(context_tokens)
    if context_arr.ndim != 2:
        raise ValueError("context_tokens must be a 2D array of shape (n_c, D).")

    n_c = context_arr.shape[0]
    if len(context_positions) != n_c:
        raise ValueError(
            f"Number of context positions ({len(context_positions)}) must match "
            f"number of context tokens ({n_c})."
        )

    if len(target_positions) == 0:
        raise ValueError("target_positions must not be empty.")

    context_set = set(context_positions)
    overlap = context_set.intersection(target_positions)
    if overlap:
        raise ValueError(
            f"target_positions overlaps with context_positions: {sorted(overlap)}"
        )

    return context_arr


def mask_tokens(target_positions, params):
    mask_vec = np.asarray(params["mask_token"], dtype=float)
    pos_table = np.asarray(params["pos"], dtype=float)
    d = mask_vec.shape[0]

    if len(target_positions) == 0:
        return np.empty((0, d), dtype=float)

    idx = np.asarray(target_positions, dtype=int)
    return mask_vec + pos_table[idx]


def predictor_input(context_tokens, context_positions, target_positions, params):
    context_arr = _validate_positions(
        context_tokens, context_positions, target_positions
    )

    W_in = np.asarray(params["W_in"], dtype=float)
    pos_table = np.asarray(params["pos"], dtype=float)

    ctx_idx = np.asarray(context_positions, dtype=int)
    projected_context = context_arr.astype(float, copy=False) @ W_in
    if ctx_idx.size > 0:
        projected_context = projected_context + pos_table[ctx_idx]

    target_masks = mask_tokens(target_positions, params)
    return np.vstack([projected_context, target_masks])


def predict_blocks(context_tokens, context_positions, blocks, params, body):
    if not blocks:
        raise ValueError("blocks must not be empty.")

    W_out = np.asarray(params["W_out"], dtype=float)
    predictions = []

    for block in blocks:
        seq = predictor_input(context_tokens, context_positions, block, params)
        hidden = body(seq)
        mask_hidden = hidden[-len(block):]
        predictions.append(mask_hidden @ W_out)

    return predictions