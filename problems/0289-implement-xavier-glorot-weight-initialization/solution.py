import numpy as np


def xavier_initialization(
    shape: tuple, mode: str = "uniform", seed: int = None
) -> np.ndarray:
    """
    Implement Xavier/Glorot weight initialization.

    Args:
        shape: Tuple of (fan_in, fan_out) representing weight matrix dimensions
        mode: 'uniform' or 'normal' initialization
        seed: Random seed for reproducibility (optional)

    Returns:
        Initialized weight matrix as numpy array
    """
    if len(shape) < 2:
        raise ValueError("shape must contain at least (fan_in, fan_out)")

    fan_in, fan_out = shape[0], shape[1]
    denom = float(fan_in + fan_out)
    if denom <= 0:
        raise ValueError("fan_in + fan_out must be positive")

    if seed is not None:
        np.random.seed(seed)

    if mode == "uniform":
        limit = np.sqrt(6.0 / denom)
        return np.random.uniform(-limit, limit, size=shape)
    elif mode == "normal":
        sigma = np.sqrt(2.0 / denom)
        return np.random.normal(loc=0.0, scale=sigma, size=shape)
    else:
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'uniform' or 'normal'.")