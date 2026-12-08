import math


def binary_cross_entropy(
    y_true: list[float], y_pred: list[float], epsilon: float = 1e-15
) -> float:
  """
    Compute binary cross-entropy loss.
    
    Args:
        y_true: True binary labels (0 or 1)
        y_pred: Predicted probabilities (between 0 and 1)
        epsilon: Small value for numerical stability
    
    Returns:
        Mean binary cross-entropy loss
    """
  if not y_true:
    return 0.0

  total_loss = 0.0
  for y, p in zip(y_true, y_pred):
    p_clipped = min(max(p, epsilon), 1.0 - epsilon)
    loss_i = -(
        y * math.log(p_clipped) + (1.0 - y) * math.log(1.0 - p_clipped)
    )
    total_loss += loss_i

  return float(total_loss / len(y_true))