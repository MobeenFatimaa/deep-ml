import numpy as np


def mean_ablate(activations: np.ndarray, mask: np.ndarray, means: np.ndarray) -> np.ndarray:
    """
    Apply mean ablation to node activations.

    Args:
        activations: Original node activations, shape (n,) or (batch, n)
        mask: Binary mask where 1 = ablate (replace with mean), 0 = keep original
        means: Precomputed mean activations for each node, shape (n,)

    Returns:
        Ablated activations with same shape as input
    """
    acts = np.asarray(activations, dtype=float)
    ablate_mask = np.asarray(mask) != 0
    mean_vals = np.broadcast_to(np.asarray(means, dtype=float), acts.shape)
    return np.where(ablate_mask, mean_vals, acts)