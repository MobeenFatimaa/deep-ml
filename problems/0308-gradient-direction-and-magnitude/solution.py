import numpy as np


def gradient_direction_magnitude(gradient: list) -> dict:
    """
    Calculate the magnitude and direction of a gradient vector.

    Args:
        gradient: A list representing the gradient vector

    Returns:
        Dictionary containing:
        - magnitude: The L2 norm of the gradient
        - direction: Unit vector in direction of steepest ascent
        - descent_direction: Unit vector in direction of steepest descent
    """
    grad_arr = np.asarray(gradient, dtype=np.float64)
    magnitude = float(np.linalg.norm(grad_arr))

    if magnitude == 0.0:
        zero_vec = [0.0] * grad_arr.size
        return {
            "magnitude": 0.0,
            "direction": zero_vec,
            "descent_direction": zero_vec.copy(),
        }

    direction = grad_arr / magnitude
    descent_direction = -direction

    return {
        "magnitude": magnitude,
        "direction": direction.tolist(),
        "descent_direction": descent_direction.tolist(),
    }