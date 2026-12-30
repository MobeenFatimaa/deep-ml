import numpy as np


def top_p_sampling(logits: list[float], p: float) -> list[float]:
    """
    Apply top-p (nucleus) sampling to filter a probability distribution.

    Args:
        logits: Raw unnormalized scores for each token
        p: Cumulative probability threshold (0 < p <= 1)

    Returns:
        Filtered and renormalized probability distribution as a list of floats
    """
    if not (0.0 < p <= 1.0):
        raise ValueError(f"p must be in (0, 1], got {p}")

    if len(logits) == 0:
        return []

    arr = np.asarray(logits, dtype=np.float64)

    # 1. Numerically stable softmax
    shifted = arr - np.max(arr)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals)

    # 2. Sort descending by probability, breaking ties by smaller original index
    indices = np.arange(len(probs))
    sorted_idx = np.lexsort((indices, -probs))
    sorted_probs = probs[sorted_idx]

    # 3. Identify minimal nucleus whose cumulative probability >= p
    cum_probs = np.cumsum(sorted_probs)
    cutoff = int(np.searchsorted(cum_probs, p, side="left")) + 1
    nucleus_idx = sorted_idx[:cutoff]

    # 4. Zero out tokens outside the nucleus and renormalize
    filtered = np.zeros_like(probs)
    filtered[nucleus_idx] = probs[nucleus_idx]

    total = np.sum(filtered)
    if total > 0.0:
        filtered /= total

    return [round(float(val), 4) for val in filtered]