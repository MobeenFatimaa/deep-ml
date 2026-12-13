import numpy as np


def matrix_determinant_and_trace(
    matrix: list[list[float]],
) -> tuple[float, float]:
    """
    Compute the determinant and trace of a square matrix.

    Args:
        matrix: A square matrix (n x n) represented as list of lists

    Returns:
        Tuple of (determinant, trace)
    """
    arr = np.asarray(matrix, dtype=float)
    det = float(np.linalg.det(arr))
    trace = float(np.trace(arr))
    return (det, trace)