import numpy as np


def _as_paired_arrays(pred, target):
    pred_arr = np.asarray(pred, dtype=float)
    target_arr = np.asarray(target, dtype=float)
    if pred_arr.shape != target_arr.shape:
        raise ValueError(
            f"Shape mismatch: pred has shape {pred_arr.shape}, "
            f"target has shape {target_arr.shape}."
        )
    return pred_arr, target_arr


def block_distance(pred, target):
    """Sum over the patches of one block of the squared L2 distance between prediction and target."""
    pred_arr, target_arr = _as_paired_arrays(pred, target)
    diff = pred_arr - target_arr
    return float(np.sum(diff * diff))


def ijepa_loss(predictions, targets):
    """Average over the blocks of block_distance."""
    if len(predictions) == 0 or len(targets) == 0:
        raise ValueError("predictions and targets must be non-empty.")
    if len(predictions) != len(targets):
        raise ValueError(
            f"Number of blocks mismatch: {len(predictions)} predictions vs "
            f"{len(targets)} targets."
        )

    total = sum(block_distance(p, t) for p, t in zip(predictions, targets))
    return float(total / len(predictions))


def ijepa_loss_and_grads(predictions, targets):
    """Return (loss, grad_predictions, grad_targets); the targets get zero gradient."""
    if len(predictions) == 0 or len(targets) == 0:
        raise ValueError("predictions and targets must be non-empty.")
    if len(predictions) != len(targets):
        raise ValueError(
            f"Number of blocks mismatch: {len(predictions)} predictions vs "
            f"{len(targets)} targets."
        )

    num_blocks = len(predictions)
    scale = 2.0 / num_blocks

    block_distances = []
    grad_predictions = []
    grad_targets = []

    for pred, target in zip(predictions, targets):
        pred_arr, target_arr = _as_paired_arrays(pred, target)
        diff = pred_arr - target_arr
        block_distances.append(float(np.sum(diff * diff)))
        grad_predictions.append(scale * diff)
        grad_targets.append(np.zeros_like(target_arr, dtype=float))

    loss = float(sum(block_distances) / num_blocks)
    return loss, grad_predictions, grad_targets