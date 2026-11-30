import numpy as np


def ffn(
    x: list[float],
    W1: list[list[float]],
    b1: list[float],
    W2: list[list[float]],
    b2: list[float],
    dropout_p: float = 0.1,
    seed: int = 42,
) -> list[float]:
    """
    Implement a position-wise feed-forward block with residual and dropout.

    Args:
        x: input vector
        W1, b1: first linear layer parameters
        W2, b2: second linear layer parameters
        dropout_p: dropout probability
        seed: random seed for reproducibility

    Returns:
        Output vector after FFN block (rounded to 4 decimals)
    """
    x_arr = np.asarray(x, dtype=float)
    W1_arr = np.asarray(W1, dtype=float)
    b1_arr = np.asarray(b1, dtype=float)
    W2_arr = np.asarray(W2, dtype=float)
    b2_arr = np.asarray(b2, dtype=float)

    hidden = np.maximum(0.0, W1_arr @ x_arr + b1_arr)
    y = W2_arr @ hidden + b2_arr

    np.random.seed(seed)
    mask = np.random.rand(y.size) > dropout_p
    scale = 1.0 / (1.0 - dropout_p) if dropout_p < 1.0 else 0.0
    y_dropped = (y * mask) * scale

    out = y_dropped + x_arr
    return [round(float(val), 4) for val in out]