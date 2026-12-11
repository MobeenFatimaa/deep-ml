import numpy as np


def momentum_optimizer(parameter, grad, velocity, learning_rate=0.01, momentum=0.9):
    """
    Update parameters using the momentum optimizer.
    Uses momentum to accelerate learning in relevant directions and dampen oscillations.
    Args:
        parameter: Current parameter value
        grad: Current gradient
        velocity: Current velocity/momentum term
        learning_rate: Learning rate (default=0.01)
        momentum: Momentum coefficient (default=0.9)
    Returns:
        tuple: (updated_parameter, updated_velocity)
    """
    param_arr = np.asarray(parameter, dtype=float)
    grad_arr = np.asarray(grad, dtype=float)
    v_arr = np.asarray(velocity, dtype=float)

    updated_velocity = momentum * v_arr + learning_rate * grad_arr
    updated_parameter = param_arr - updated_velocity

    return np.round(updated_parameter, 5), np.round(updated_velocity, 5)