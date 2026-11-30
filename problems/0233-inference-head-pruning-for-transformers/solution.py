import numpy as np


def prune_attention_heads(
    attention_weights: np.ndarray,
    head_importance_scores: np.ndarray,
    pruning_ratio: float,
) -> tuple[np.ndarray, list[int]]:
    """
    Prune less important attention heads to reduce inference cost.

    Transformer models have redundant heads. Research shows 50% of
    BERT heads can be removed with fewer than 1% accuracy loss.

    Args:
        attention_weights: Attention weights from all heads
          Shape: (num_heads, seq_len, seq_len)
        head_importance_scores: Importance score per head
          Shape: (num_heads,)
          Higher score = more important
        pruning_ratio: Fraction of heads to prune
          Range: 0.0 (keep all) to 1.0 (prune all)

    Returns:
        Tuple of (pruned_attention_weights, kept_head_indices):
- pruned_attention_weights: Reduced attention matrices
- kept_head_indices: List of preserved head indices
    """
    attn = np.asarray(attention_weights)
    scores = np.asarray(head_importance_scores)
    num_heads = attn.shape[0]

    num_keep = int(round(num_heads * (1.0 - pruning_ratio)))
    num_keep = max(0, min(num_heads, num_keep))

    if num_keep == 0:
        kept_indices = []
        pruned_attn = np.empty((0, *attn.shape[1:]), dtype=attn.dtype)
    else:
        ranked = np.argsort(-scores, kind="mergesort")[:num_keep]
        kept_indices = sorted(int(idx) for idx in ranked)
        pruned_attn = attn[kept_indices]

    return pruned_attn, kept_indices