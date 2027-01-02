import numpy as np


def codebook_losses(logits, targets, pad=-1):
    """Return the mean cross-entropy of each codebook, or None if it has no real targets."""
    logits = np.asarray(logits, dtype=float)
    targets = np.asarray(targets)

    S, Q, K = logits.shape

    # Numerically stable log-softmax
    max_logits = np.max(logits, axis=2, keepdims=True)
    log_sum_exp = max_logits + np.log(
        np.sum(np.exp(logits - max_logits), axis=2, keepdims=True)
    )

    # Replace padding targets temporarily to avoid invalid indexing
    mask = targets != pad
    safe_targets = np.where(mask, targets, 0)

    # Select the logit corresponding to each target
    selected = logits[
        np.arange(S)[:, None],
        np.arange(Q)[None, :],
        safe_targets
    ]

    # Calculate negative log-probabilities
    losses_per_step = log_sum_exp.squeeze(axis=2) - selected

    losses = []

    for q in range(Q):
        valid = mask[:, q]

        if not np.any(valid):
            losses.append(None)
        else:
            losses.append(float(np.mean(losses_per_step[valid, q])))

    return losses


def weighted_loss(losses, weights):
    """Return the weighted mean of the losses that are not None."""
    total = 0.0
    total_weight = 0.0

    for loss, weight in zip(losses, weights):
        if loss is not None:
            total += weight * loss
            total_weight += weight

    return round(total / total_weight, 4)


def first_codebook_share(losses, weights):
    """Return the fraction of the weighted sum that comes from codebook 0."""
    total = sum(
        loss * weight
        for loss, weight in zip(losses, weights)
        if loss is not None
    )

    first_contribution = weights[0] * losses[0]

    return round(first_contribution / total, 4)