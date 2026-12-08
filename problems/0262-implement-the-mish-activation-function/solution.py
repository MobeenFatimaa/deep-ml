import math


def mish(x: float) -> float:
  """
    Compute the Mish activation function.

    Args:
        x (float): Input value

    Returns:
        float: Mish activation value rounded to 4 decimal places
    """
  if x > 20.0:
    sp = x
  elif x < -20.0:
    sp = math.exp(x)
  else:
    sp = math.log1p(math.exp(x))

  value = x * math.tanh(sp)
  return round(value, 4)