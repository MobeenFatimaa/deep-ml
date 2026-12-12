import numpy as np


def discounted_return(rewards, gamma):
    """
    Compute the discounted return for a given list of rewards.
    Args:
      rewards (list of float): sequence of rewards R_{t+1}, R_{t+2}, ...
      gamma (float): discount factor (0 <= gamma <= 1)
    Returns:
      float: discounted return G_t
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.size == 0:
        return 0.0

    exponents = np.arange(r.size, dtype=np.float64)
    weights = np.float64(gamma) ** exponents
    return float(np.sum(r * weights))