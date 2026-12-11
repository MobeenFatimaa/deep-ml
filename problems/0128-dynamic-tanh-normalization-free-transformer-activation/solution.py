import numpy as np


def dynamic_tanh(
    x: np.ndarray, alpha: float, gamma: float, beta: float
) -> list[float]:
    x_arr = np.asarray(x, dtype=float)
    gamma_arr = np.asarray(gamma, dtype=float)
    beta_arr = np.asarray(beta, dtype=float)

    out = gamma_arr * np.tanh(alpha * x_arr) + beta_arr
    return np.round(out, 4).tolist()