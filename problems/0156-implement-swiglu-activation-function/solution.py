import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    pos_mask = z >= 0
    result = np.empty_like(z, dtype=np.float64)

    # Standard form for non-negative values avoids exp(large positive)
    result[pos_mask] = 1.0 / (1.0 + np.exp(-z[pos_mask]))

    # Equivalent form exp(z) / (1 + exp(z)) for negative values avoids exp(-z) overflow
    exp_z = np.exp(z[~pos_mask])
    result[~pos_mask] = exp_z / (1.0 + exp_z)

    return result


def SwiGLU(x: np.ndarray) -> np.ndarray:
    """
    Args:
        x: np.ndarray of shape (batch_size, 2d)
    Returns:
        np.ndarray of shape (batch_size, d)
    """
    x = np.asarray(x, dtype=np.float64)
    d = x.shape[-1] // 2

    x1 = x[:, :d]
    x2 = x[:, d:]

    swish_x2 = x2 * _sigmoid(x2)
    return x1 * swish_x2