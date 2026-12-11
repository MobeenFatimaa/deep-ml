import numpy as np


def adagrad_optimizer(parameter, grad, G, learning_rate=0.01, epsilon=1e-8):
    """
    Update parameters using the Adagrad optimizer.
    Adapts the learning rate for each parameter based on the historical gradients.
    Args:
        parameter: Current parameter value
        grad: Current gradient
        G: Accumulated squared gradients
        learning_rate: Learning rate (default=0.01)
        epsilon: Small constant for numerical stability (default=1e-8)
    Returns:
        tuple: (updated_parameter, updated_G)
    """
    if learning_rate < 0:
        raise ValueError("learning_rate must be non-negative.")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    param_arr = np.asarray(parameter, dtype=float)
    grad_arr = np.asarray(grad, dtype=float)
    g_arr = np.asarray(G, dtype=float)

    np.broadcast_shapes(param_arr.shape, grad_arr.shape, g_arr.shape)

    updated_g = g_arr + (grad_arr ** 2)
    updated_parameter = param_arr - (
        (learning_rate / np.sqrt(updated_g + epsilon)) * grad_arr
    )

    return np.round(updated_parameter, 5), np.round(updated_g, 5)