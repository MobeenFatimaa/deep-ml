import numpy as np


def moe_load_balancing_loss(gate_logits, num_experts, alpha=0.01):
    """
    Compute the load balancing auxiliary loss for a Mixture of Experts layer.

    Args:
        gate_logits: numpy array of shape (num_tokens, num_experts), raw gating scores
        num_experts: int, number of experts
        alpha: float, scaling coefficient for the loss

    Returns:
        float: load balancing loss rounded to 4 decimal places
    """
    logits = np.asarray(gate_logits, dtype=np.float64)
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D gate_logits, got shape {logits.shape}")

    num_tokens, cols = logits.shape
    if num_tokens == 0 or num_experts < 1:
        raise ValueError("num_tokens must be >= 1 and num_experts must be >= 1.")
    if cols != num_experts:
        raise ValueError(
            f"gate_logits second dimension ({cols}) does not match num_experts ({num_experts})."
        )

    # 1. Numerically stable softmax over experts per token
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    # 2. Fraction of tokens routed to each expert (argmax)
    top_experts = np.argmax(logits, axis=-1)
    f = np.bincount(top_experts, minlength=num_experts) / num_tokens

    # 3. Mean routing probability per expert across tokens
    P = np.mean(probs, axis=0)

    # 4. Auxiliary load-balancing loss: alpha * N * sum(f_i * P_i)
    loss = alpha * num_experts * np.sum(f * P)
    return round(float(loss), 4)