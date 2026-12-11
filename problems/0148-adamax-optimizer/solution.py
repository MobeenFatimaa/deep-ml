import numpy as np


def adamax_optimizer(
    parameter,
    grad,
    m,
    u,
    t,
    learning_rate=0.002,
    beta1=0.9,
    beta2=0.999,
    epsilon=1e-8,
):
    """
    Update parameters using the Adamax optimizer.
    Args:
        parameter: Current parameter value
        grad: Current gradient
        m: First moment estimate
        u: Exponentially weighted infinity norm estimate
        t: Current time step (1-indexed)
        learning_rate: Learning rate (default=0.002)
        beta1: Decay rate for first moment (default=0.9)
        beta2: Decay rate for infinity norm (default=0.999)
        epsilon: Small constant for numerical stability (default=1e-8)
    Returns:
        tuple: (updated_parameter, updated_m, updated_u)
    """
    if t < 1:
        raise ValueError("t must be >= 1 for bias correction.")

    param_arr = np.asarray(parameter, dtype=float)
    grad_arr = np.asarray(grad, dtype=float)
    m_arr = np.asarray(m, dtype=float)
    u_arr = np.asarray(u, dtype=float)

    m_new = beta1 * m_arr + (1.0 - beta1) * grad_arr
    u_new = np.maximum(beta2 * u_arr, np.abs(grad_arr))
    m_hat = m_new / (1.0 - (beta1 ** t))

    param_new = param_arr - ((learning_rate / (u_new + epsilon)) * m_hat)

    return np.round(param_new, 5), np.round(m_new, 5), np.round(u_new, 5)