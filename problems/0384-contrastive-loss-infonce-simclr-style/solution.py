import numpy as np


def _logsumexp(x: np.ndarray) -> float:
    m = np.max(x)
    return float(m + np.log(np.sum(np.exp(x - m))))


def contrastive_loss(embeddings: np.ndarray, temperature: float) -> float:
    """
    Compute the NT-Xent (SimCLR-style) contrastive loss.

    Args:
        embeddings: Array of shape (2N, d) where consecutive pairs
                    (2i, 2i+1) are positive pairs.
        temperature: Temperature scaling parameter (tau > 0).

    Returns:
        The mean contrastive loss as a float.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {emb.shape}")

    two_n, _ = emb.shape
    if two_n < 2 or two_n % 2 != 0:
        raise ValueError(f"Expected an even number of embeddings >= 2, got {two_n}")

    # 1. L2-normalize embeddings and compute temperature-scaled cosine similarities
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norm_emb = emb / np.maximum(norms, 1e-12)
    logits = (norm_emb @ norm_emb.T) / temperature

    # 2. Compute per-anchor NT-Xent loss excluding self from the denominator
    losses = np.empty(two_n, dtype=np.float64)
    all_indices = np.arange(two_n)

    for i in range(two_n):
        pos_idx = i ^ 1  # (0,1), (2,3), (4,5), ...
        neg_mask = all_indices != i
        pos_logit = logits[i, pos_idx]
        denom_lse = _logsumexp(logits[i, neg_mask])
        losses[i] = -pos_logit + denom_lse

    return float(np.mean(losses))