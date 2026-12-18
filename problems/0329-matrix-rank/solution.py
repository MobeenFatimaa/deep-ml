import numpy as np

def matrix_rank(A: np.ndarray, tol: float = 1e-10) -> int:
    """
    Compute the rank of a matrix using Gaussian elimination with partial pivoting.
    """
    M = np.array(A, dtype=float, copy=True)
    if M.ndim != 2:
        raise ValueError("A must be a 2D array")

    m, n = M.shape
    rank = 0
    row = 0

    for col in range(n):
        if row >= m:
            break

        # Partial pivoting: find the row with the largest magnitude in this column
        pivot_rel = int(np.argmax(np.abs(M[row:, col])))
        pivot_row = row + pivot_rel
        pivot_val = M[pivot_row, col]

        if abs(pivot_val) <= tol:
            # Column is effectively zero below `row`; skip it
            continue

        if pivot_row != row:
            M[[row, pivot_row]] = M[[pivot_row, row]]

        # Eliminate entries below the pivot
        pivot_val = M[row, col]
        factors = M[row + 1 :, col] / pivot_val
        M[row + 1 :, col:] -= factors[:, None] * M[row, col:]

        rank += 1
        row += 1

    return rank