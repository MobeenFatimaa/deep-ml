import numpy as np


def triplet_margin_loss(
    anchor: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    margin: float = 1.0,
) -> float:
    """
    Compute the triplet margin loss for metric learning.

    Args:
        anchor: Anchor embeddings, shape (D,) for single or (N, D) for batch
        positive: Positive embeddings (same class as anchor), same shape as anchor
        negative: Negative embeddings (different class from anchor), same shape as anchor
        margin: Minimum desired distance gap between positive and negative pairs

    Returns:
        Mean triplet margin loss as a float
    """
    a = np.asarray(anchor, dtype=np.float64)
    p = np.asarray(positive, dtype=np.float64)
    n = np.asarray(negative, dtype=np.float64)

    if not (a.shape == p.shape == n.shape):
        raise ValueError(
            f"Shape mismatch: anchor={a.shape}, positive={p.shape}, negative={n.shape}"
        )
    if a.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D embeddings, got ndim={a.ndim}")

    a_2d = np.atleast_2d(a)
    p_2d = np.atleast_2d(p)
    n_2d = np.atleast_2d(n)

    d_pos = np.linalg.norm(a_2d - p_2d, axis=1)
    d_neg = np.linalg.norm(a_2d - n_2d, axis=1)

    losses = np.maximum(0.0, d_pos - d_neg + margin)
    return float(np.mean(losses))