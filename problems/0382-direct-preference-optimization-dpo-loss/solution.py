import numpy as np


def dpo_loss(
    log_probs_chosen_policy: list,
    log_probs_rejected_policy: list,
    log_probs_chosen_ref: list,
    log_probs_rejected_ref: list,
    beta: float,
) -> dict:
    """
    Compute the Direct Preference Optimization (DPO) loss.

    Args:
        log_probs_chosen_policy: Log-probs of chosen responses under policy
        log_probs_rejected_policy: Log-probs of rejected responses under policy
        log_probs_chosen_ref: Log-probs of chosen responses under reference model
        log_probs_rejected_ref: Log-probs of rejected responses under reference model
        beta: Temperature parameter for KL constraint strength

    Returns:
        Dictionary with 'loss', 'chosen_rewards', and 'rejected_rewards'
    """
    pi_chosen = np.asarray(log_probs_chosen_policy, dtype=np.float64)
    pi_rejected = np.asarray(log_probs_rejected_policy, dtype=np.float64)
    ref_chosen = np.asarray(log_probs_chosen_ref, dtype=np.float64)
    ref_rejected = np.asarray(log_probs_rejected_ref, dtype=np.float64)

    chosen_log_ratios = pi_chosen - ref_chosen
    rejected_log_ratios = pi_rejected - ref_rejected

    chosen_rewards = beta * chosen_log_ratios
    rejected_rewards = beta * rejected_log_ratios

    logits = chosen_rewards - rejected_rewards
    # -log(sigmoid(logits)) == log(1 + exp(-logits)) == logaddexp(0, -logits)
    per_sample_loss = np.logaddexp(0.0, -logits)
    mean_loss = float(np.mean(per_sample_loss))

    return {
        "loss": round(mean_loss, 4),
        "chosen_rewards": [round(float(x), 4) for x in chosen_rewards],
        "rejected_rewards": [round(float(x), 4) for x in rejected_rewards],
    }