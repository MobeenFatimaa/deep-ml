import math


def tanh(x: float) -> float:
  """
    Implements the Tanh (hyperbolic tangent) activation function.

    Args:
        x (float): Input value

    Returns:
        float: The tanh of the input, rounded to 4 decimal places
    """
  pos_exp = math.exp(x)
  neg_exp = math.exp(-x)
  value = (pos_exp - neg_exp) / (pos_exp + neg_exp)
  return round(value, 4)