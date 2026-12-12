import numpy as np


def discounted_return(rewards, gamma: float) -> float:
    """
    Compute the discounted return starting from timestep 0.

    Args:
        rewards: List or np.ndarray of rewards [r_0, r_1, ..., r_{T-1}].
        gamma: Discount factor in (0, 1].

    Returns:
        float: Discounted return sum_{t=0}^{T-1} (gamma ** t) * r_t.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.size == 0:
        return 0.0

    discounts = gamma ** np.arange(r.size, dtype=np.float64)
    return float(np.sum(r * discounts))
    