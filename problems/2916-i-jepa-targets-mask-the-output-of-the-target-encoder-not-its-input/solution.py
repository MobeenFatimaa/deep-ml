import numpy as np


def _validate_blocks(num_patches: int, blocks) -> list[list[int]]:
    if not blocks:
        raise ValueError("blocks must be non-empty.")

    validated: list[list[int]] = []
    for block in blocks:
        if not block:
            raise ValueError("Each block must be non-empty.")
        indices: list[int] = []
        for idx in block:
            if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
                raise ValueError("Block indices must be integers.")
            i = int(idx)
            if i < 0 or i >= num_patches:
                raise ValueError(f"Patch index {i} out of range [0, {num_patches - 1}].")
            indices.append(i)
        validated.append(indices)
    return validated


def toy_encoder(x, positions, params):
    """One attention layer: h = x W_embed + pos[positions]; return h + softmax(scores) (h W_v)."""
    x_arr = np.asarray(x, dtype=float)
    pos_table = np.asarray(params["pos"], dtype=float)
    W_embed = np.asarray(params["W_embed"], dtype=float)
    W_q = np.asarray(params["W_q"], dtype=float)
    W_k = np.asarray(params["W_k"], dtype=float)
    W_v = np.asarray(params["W_v"], dtype=float)

    pos_indices = [int(p) for p in positions]
    if len(pos_indices) != x_arr.shape[0]:
        raise ValueError("positions length must match number of rows in x.")
    if any(p < 0 or p >= pos_table.shape[0] for p in pos_indices):
        raise ValueError("Position index out of bounds for pos table.")

    h = x_arr @ W_embed + pos_table[pos_indices]

    q = h @ W_q
    k = h @ W_k
    v = h @ W_v

    d = q.shape[-1]
    scores = (q @ k.T) / np.sqrt(d)

    # Numerically stable row-wise softmax
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    attn = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    out = h + attn @ v
    return out


def output_masked_targets(patches, blocks, encoder):
    """Encode all patches once, then pick each block's rows. Return (targets, n_forward)."""
    patches_arr = np.asarray(patches)
    num_patches = patches_arr.shape[0]
    validated_blocks = _validate_blocks(num_patches, blocks)

    all_positions = list(range(num_patches))
    encoded = np.asarray(encoder(patches_arr, all_positions))
    n_forward = 1

    targets = [encoded[block] for block in validated_blocks]
    return targets, n_forward


def input_masked_targets(patches, blocks, encoder):
    """Encode each block's patches alone. Return (targets, n_forward)."""
    patches_arr = np.asarray(patches)
    num_patches = patches_arr.shape[0]
    validated_blocks = _validate_blocks(num_patches, blocks)

    targets = []
    n_forward = 0
    for block in validated_blocks:
        block_patches = patches_arr[block]
        encoded_block = np.asarray(encoder(block_patches, block))
        n_forward += 1
        targets.append(encoded_block)

    return targets, n_forward