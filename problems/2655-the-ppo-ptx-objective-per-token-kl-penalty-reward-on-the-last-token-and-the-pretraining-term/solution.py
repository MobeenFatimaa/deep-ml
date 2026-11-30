import numpy as np


def token_rewards(score, logp_rl, logp_sft, beta=0.02):
    """Per-token rewards: KL penalty at every token, the RM score on the last one."""
    rl = np.asarray(logp_rl, dtype=float)
    sft = np.asarray(logp_sft, dtype=float)

    rewards = -beta * (rl - sft)
    rewards[-1] += float(score)

    return [round(float(r), 6) for r in rewards]


def ppo_ptx_objective(scores, logp_rl, logp_sft, pretrain_logp, beta=0.02, gamma=27.8):
    """KL-penalized reward term, pretraining log-likelihood term, and the combined objective."""
    log_ratios = [
        float(np.sum(np.asarray(rl_seq, dtype=float) - np.asarray(sft_seq, dtype=float)))
        for rl_seq, sft_seq in zip(logp_rl, logp_sft)
    ]
    rl_values = [
        float(score) - beta * log_ratio
        for score, log_ratio in zip(scores, log_ratios)
    ]

    mean_log_ratio = float(np.mean(log_ratios))
    rl_term = float(np.mean(rl_values))

    if len(pretrain_logp) == 0:
        ptx_term = 0.0
    else:
        seq_log_likelihoods = [float(np.sum(np.asarray(seq, dtype=float))) for seq in pretrain_logp]
        ptx_term = float(np.mean(seq_log_likelihoods))

    objective = rl_term + gamma * ptx_term

    return {
        "mean_log_ratio": round(mean_log_ratio, 4),
        "rl_term": round(rl_term, 4),
        "ptx_term": round(ptx_term, 4),
        "objective": round(objective, 4),
    }


def rlhf_settings(iteration, n_episodes=256000):
    """InstructGPT's RLHF settings, with the warmed-up learning-rate scale for this iteration."""
    batch = 512
    minibatch = 64
    minibatches = batch // minibatch
    inner_epochs = 1
    iterations = n_episodes // batch
    gradient_steps = iterations * minibatches * inner_epochs

    if iteration < 10:
        lr_scale = 0.1 + 0.9 * (iteration / 10.0)
    else:
        lr_scale = 1.0

    return {
        "batch": batch,
        "minibatch": minibatch,
        "minibatches": minibatches,
        "inner_epochs": inner_epochs,
        "iterations": iterations,
        "gradient_steps": gradient_steps,
        "beta": 0.02,
        "gamma": 27.8,
        "clip": 0.2,
        "ema_decay": 0.992,
        "pretrain_per_minibatch": 8 * minibatch,
        "pretrain_total": 8 * n_episodes,
        "lr_scale": round(float(lr_scale), 10),
    }


def ema_update(ema, params, decay=0.992):
    """One update of the exponential moving average of the weights."""
    ema_arr = np.asarray(ema, dtype=float)
    params_arr = np.asarray(params, dtype=float)
    updated = decay * ema_arr + (1.0 - decay) * params_arr
    return [round(float(val), 6) for val in updated]