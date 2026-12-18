import numpy as np


def gaussian_mle(data: np.ndarray) -> tuple:
    """
    Compute Maximum Likelihood Estimates for Gaussian distribution parameters.
    """
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("data must be a non-empty 1D array")

    mean_mle = float(np.mean(x))
    variance_mle = float(np.mean((x - mean_mle) ** 2))
    return (mean_mle, variance_mle)