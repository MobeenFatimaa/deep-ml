import math


def swish(x: float) -> float:
    """
    Compute the Swish activation function.

    Args:
        x (float): Input value

    Returns:
        float: Swish activation value
    """
    sigmoid = 1.0 / (1.0 + math.exp(-x))
    val = x * sigmoid
    return round(val, 4)