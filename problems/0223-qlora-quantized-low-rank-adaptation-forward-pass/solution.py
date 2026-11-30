import numpy as np


def qlora_forward(
    x: list[list[float]],
    quantized_W: list[list[int]],
    scale: float,
    zero_point: float,
    A: list[list[float]],
    B: list[list[float]],
    alpha: float = 1.0,
) -> list[list[float]]:
    """
    QLoRA forward pass with 4-bit quantized frozen weights.

    Args:
        x: Input matrix (batch_size x in_features)
        quantized_W: 4-bit quantized weights (in_features x out_features)
                     Values are integers that need to be dequantized
        scale: Quantization scale factor
        zero_point: Quantization zero point for dequantization
        A: LoRA matrix A (rank x out_features) - full precision
        B: LoRA matrix B (in_features x rank) - full precision
        alpha: LoRA scaling factor

    Returns:
        Output matrix (batch_size x out_features)
    """
    x_arr = np.asarray(x, dtype=float)
    qW_arr = np.asarray(quantized_W, dtype=float)
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)

    W = qW_arr * scale + zero_point
    rank = A_arr.shape[0]
    lora_scale = alpha / rank

    frozen_out = x_arr @ W
    lora_out = (x_arr @ B_arr) @ A_arr * lora_scale

    Y = frozen_out + lora_out
    return [[float(val) for val in row] for row in Y]