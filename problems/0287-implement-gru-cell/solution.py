import numpy as np


def _sigmoid(a: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(a, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def gru_cell(
    x: np.ndarray,
    h_prev: np.ndarray,
    W_z: np.ndarray,
    U_z: np.ndarray,
    b_z: np.ndarray,
    W_r: np.ndarray,
    U_r: np.ndarray,
    b_r: np.ndarray,
    W_h: np.ndarray,
    U_h: np.ndarray,
    b_h: np.ndarray,
) -> np.ndarray:
    """
    Implements a single GRU cell forward pass.

    Args:
        x: Input vector of shape (input_size,)
        h_prev: Previous hidden state of shape (hidden_size,)
        W_z, W_r, W_h: Weight matrices for input
        U_z, U_r, U_h: Weight matrices for hidden state
        b_z, b_r, b_h: Bias vectors

    Returns:
        h_next: New hidden state of shape (hidden_size,)
    """
    x = np.asarray(x, dtype=np.float64)
    h_prev = np.asarray(h_prev, dtype=np.float64)

    z = _sigmoid(W_z @ x + U_z @ h_prev + np.asarray(b_z, dtype=np.float64))
    r = _sigmoid(W_r @ x + U_r @ h_prev + np.asarray(b_r, dtype=np.float64))

    gated_h_prev = r * h_prev
    h_tilde = np.tanh(
        W_h @ x + U_h @ gated_h_prev + np.asarray(b_h, dtype=np.float64)
    )

    h_next = (1.0 - z) * h_prev + z * h_tilde
    return h_next