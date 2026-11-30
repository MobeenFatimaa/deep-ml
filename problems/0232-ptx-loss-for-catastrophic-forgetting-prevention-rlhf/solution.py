import numpy as np


def compute_ptx_loss(
    rl_loss: float,
    pretrain_logits: np.ndarray,
    pretrain_labels: np.ndarray,
    beta_ptx: float = 0.1,
) -> tuple[float, float, float]:
    """
    Compute PTX (Pre-training) Loss to prevent catastrophic forgetting in RLHF.

    PTX Loss = RL Loss + beta_ptx * Cross-Entropy Loss

    Prevents model from forgetting general capabilities while
    fine-tuning with reinforcement learning from human feedback.

    Args:
        rl_loss: Reinforcement learning loss (e.g., PPO objective)
        pretrain_logits: Model logits on pre-training batch
          Shape: (batch_size, vocab_size)
        pretrain_labels: True token indices
          Shape: (batch_size,)
        beta_ptx: Weight coefficient (typically 0.05-0.2)

    Returns:
        Tuple of (total_loss, ce_loss, weighted_ce_loss):
- total_loss: L_RL + beta_ptx * L_CE
- ce_loss: Cross-entropy on pre-training data
- weighted_ce_loss: beta_ptx * L_CE
    """
    logits = np.asarray(pretrain_logits, dtype=float)
    labels = np.asarray(pretrain_labels, dtype=int)

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

    batch_indices = np.arange(labels.shape[0])
    ce_loss = float(-np.mean(log_probs[batch_indices, labels]))
    weighted_ce_loss = float(beta_ptx * ce_loss)
    total_loss = float(rl_loss + weighted_ce_loss)

    return (total_loss, ce_loss, weighted_ce_loss)