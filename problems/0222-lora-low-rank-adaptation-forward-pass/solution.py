import numpy as np


def lora_forward(
    x: list[list[float]],
    W: list[list[float]],
    A: list[list[float]],
    B: list[list[float]],
    alpha: float = 1.0,
) -> list[list[float]]:
    """
    Compute the LoRA forward pass.

    Args:
        x: Input matrix (batch_size x in_features)
        W: Frozen pretrained weights (in_features x out_features)
        A: LoRA matrix A (rank x out_features)
        B: LoRA matrix B (in_features x rank)
        alpha: LoRA scaling factor

    Returns:
        Output matrix (batch_size x out_features)
    """
    x_arr = np.asarray(x, dtype=float)
    W_arr = np.asarray(W, dtype=float)
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)

    r = A_arr.shape[0]
    scale = alpha / r

    frozen_out = x_arr @ W_arr
    lora_out = (x_arr @ B_arr) @ A_arr * scale

    y = frozen_out + lora_out
    return [[float(val) for val in row] for row in y]