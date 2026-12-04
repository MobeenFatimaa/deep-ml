import numpy as np


def _validate_matrix_and_k(A, k):
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")

    if not isinstance(A, list) or len(A) == 0:
        raise ValueError("A must be a non-empty square matrix")

    n = len(A)
    for row in A:
        if not isinstance(row, list) or len(row) != n:
            raise ValueError("A must be a non-empty square matrix")

    return np.array(A, dtype=float), n


def _to_rounded_real_list(mat):
    return [
        [round(float(np.real(val)), 4) + 0.0 for val in row]
        for row in mat
    ]


def power_by_repeated_multiplication(A, k):
    """A^k by multiplying the identity by A, k times; list of lists rounded to 4 decimals."""
    mat, n = _validate_matrix_and_k(A, k)
    result = np.eye(n, dtype=float)
    for _ in range(k):
        result = result @ mat
    return _to_rounded_real_list(result)


def power_by_eigenbasis(A, k, tol=1e-8):
    """A^k as P D^k P^-1 from unit eigenvectors; ValueError if A is not diagonalizable."""
    mat, _ = _validate_matrix_and_k(A, k)
    eigvals, eigvecs = np.linalg.eig(mat.astype(complex))

    norms = np.linalg.norm(eigvecs, axis=0)
    if np.any(norms == 0):
        raise ValueError("Eigenvector has zero norm")

    P = eigvecs / norms
    if abs(np.linalg.det(P)) < tol:
        raise ValueError("Eigenvectors do not span the space within tolerance")

    P_inv = np.linalg.inv(P)
    D_k = np.diag(eigvals ** k)
    result = P @ D_k @ P_inv
    return _to_rounded_real_list(result)


def fibonacci_by_eigenbasis(n):
    """F(n) as an int, from the top-right entry of [[0, 1], [1, 1]]^n computed through the eigenbasis."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")

    if n == 0:
        return 0

    powered = power_by_eigenbasis([[0, 1], [1, 1]], n)
    return int(round(powered[0][1]))