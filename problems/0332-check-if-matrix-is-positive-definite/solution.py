import numpy as np

def check_positive_definite(matrix: list) -> dict:
    """
    Check if a matrix is positive definite and compute its eigenvalues.
    """
    A = np.asarray(matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("matrix must be a non-empty square 2D list/array")

    is_symmetric = bool(np.allclose(A, A.T, atol=1e-8))

    if is_symmetric:
        eigvals = np.linalg.eigvalsh(A)
    else:
        eigvals = np.sort(np.linalg.eigvals(A).real)

    is_pd = bool(is_symmetric and np.all(eigvals > 1e-10))

    rounded_eigvals = [
        0.0 if round(float(val), 4) == 0.0 else round(float(val), 4)
        for val in eigvals
    ]

    return {
        "is_positive_definite": is_pd,
        "eigenvalues": rounded_eigvals,
    }