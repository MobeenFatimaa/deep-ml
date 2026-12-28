import numpy as np


def raft_alignment(
    stages_log_probs: list[list[list[list[float]]]],
    stages_rewards: list[list[list[float]]],
) -> list[float]:
    """
    Simulate the RAFT alignment loop over T stages.

    At each stage:
      Step 1: Candidates are provided (K responses per prompt).
      Step 2: For each prompt, select the response with the highest reward.
      Step 3: Compute SFT loss (mean NLL) on the selected responses.

    Args:
        stages_log_probs: Log probs across T stages.
            Shape: [T][num_prompts][K][num_tokens]
        stages_rewards: Rewards across T stages.
            Shape: [T][num_prompts][K]

    Returns:
        List of T SFT losses, each rounded to 4 decimal places.
    """
    losses: list[float] = []

    for stage_log_probs, stage_rewards in zip(stages_log_probs, stages_rewards):
        selected_token_log_probs: list[float] = []

        for prompt_log_probs, prompt_rewards in zip(stage_log_probs, stage_rewards):
            best_idx = int(np.argmax(prompt_rewards))
            selected_token_log_probs.extend(prompt_log_probs[best_idx])

        mean_nll = -float(np.mean(selected_token_log_probs))
        losses.append(round(mean_nll, 4))

    return losses