import numpy as np


def infonce_critic_loss(F):
    """Return (loss, per_row) for the InfoNCE critic loss of a square matrix of critic values."""
    arr = np.asarray(F, dtype=np.float64)

    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[0] != arr.shape[1]:
        raise ValueError("F must be a non-empty 2D square matrix of shape (B, B).")

    # Numerically stable row-wise logsumexp: max_j F_ij + log(sum_j exp(F_ij - max_j F_ij))
    row_max = np.max(arr, axis=1, keepdims=True)
    log_sum_exp = row_max[:, 0] + np.log(np.sum(np.exp(arr - row_max), axis=1))

    diag = np.diag(arr)
    per_row = -diag + log_sum_exp
    loss = float(np.sum(per_row))

    return loss, per_row