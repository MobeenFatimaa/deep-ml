import numpy as np


def clip_gradients_by_value(gradients: np.ndarray, clip_value: float) -> np.ndarray:
    """
    Clip gradient values to be within [-clip_value, clip_value].

    Args:
        gradients: A numpy array representing gradients (any shape)
        clip_value: The maximum absolute value for any gradient element (non-negative)

    Returns:
        Clipped gradients with same shape as input
    """
    if clip_value < 0:
        raise ValueError("clip_value must be non-negative.")

    grad_arr = np.asarray(gradients)
    return np.clip(grad_arr, -clip_value, clip_value)