import numpy as np


def he_initialization(
    n_in: int,
    n_out: int,
    mode: str = "fan_in",
    distribution: str = "normal",
    seed: int = None,
) -> np.ndarray:
    """
    Implement He (Kaiming) weight initialization.

    Parameters:
    n_in: number of input units
    n_out: number of output units
    mode: 'fan_in' or 'fan_out'
    distribution: 'normal' or 'uniform'
    seed: random seed for reproducibility

    Returns:
    numpy array of shape (n_in, n_out) with He-initialized weights
    """
    if mode == "fan_in":
        fan = n_in
    elif mode == "fan_out":
        fan = n_out
    else:
        raise ValueError(f"Unsupported mode: {mode}. Expected 'fan_in' or 'fan_out'.")

    if seed is not None:
        np.random.seed(seed)

    if distribution == "normal":
        sigma = np.sqrt(2.0 / fan)
        return np.random.randn(n_in, n_out) * sigma
    if distribution == "uniform":
        limit = np.sqrt(6.0 / fan)
        return np.random.uniform(-limit, limit, size=(n_in, n_out))

    raise ValueError(
        f"Unsupported distribution: {distribution}. Expected 'normal' or 'uniform'."
    )