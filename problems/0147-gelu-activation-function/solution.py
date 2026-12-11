import numpy as np


def GeLU(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    inner = np.sqrt(2.0 / np.pi) * (x_arr + 0.044715 * (x_arr ** 3))
    out = 0.5 * x_arr * (1.0 + np.tanh(inner))
    return np.round(out, 4)