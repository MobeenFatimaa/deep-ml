import numpy as np

def lu_decomposition(A: list) -> tuple:
    """
    Perform LU decomposition on a square matrix using Doolittle's method.
    """
    M = np.asarray(A, dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("A must be a non-empty square 2D list/array")

    n = M.shape[0]
    L = np.eye(n, dtype=float)
    U = np.zeros((n, n), dtype=float)

    for i in range(n):
        # Compute row i of U
        for j in range(i, n):
            U[i, j] = M[i, j] - np.dot(L[i, :i], U[:i, j])

        if abs(U[i, i]) < 1e-12:
            raise ValueError(f"Zero pivot encountered at index {i}; pivoting is required.")

        # Compute column i of L below the diagonal
        for j in range(i + 1, n):
            L[j, i] = (M[j, i] - np.dot(L[j, :i], U[:i, i])) / U[i, i]

    return L, U