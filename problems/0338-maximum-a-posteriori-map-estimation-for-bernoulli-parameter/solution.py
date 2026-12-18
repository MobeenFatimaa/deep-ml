import numpy as np


def map_estimate_bernoulli(observations: list, alpha: float, beta: float) -> float:
    """
    Compute the Maximum A Posteriori (MAP) estimate for a Bernoulli parameter.
    """
    obs = np.asarray(observations, dtype=float)
    k = float(np.sum(obs)) if obs.size > 0 else 0.0
    n = float(obs.size)

    alpha_post = float(alpha) + k
    beta_post = float(beta) + (n - k)

    denom = alpha_post + beta_post - 2.0
    if denom <= 0.0:
        # Uniform posterior Beta(1, 1): no unique interior mode
        theta_map = 0.0
    elif alpha_post <= 1.0:
        theta_map = 0.0
    elif beta_post <= 1.0:
        theta_map = 1.0
    else:
        theta_map = (alpha_post - 1.0) / denom

    return round(float(theta_map), 4)