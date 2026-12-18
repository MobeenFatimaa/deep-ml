import numpy as np

def is_linearly_independent(vectors: list[list[float]], tol: float = 1e-10) -> bool:
    """
    Check if a set of vectors is linearly independent.
    """
    k = len(vectors)
    if k == 0:
        return True

    M = np.asarray(vectors, dtype=float)
    if M.ndim != 2:
        raise ValueError("vectors must be a non-empty list of equal-length vectors")

    _, d = M.shape
    if k > d:
        return False

    rank = int(np.linalg.matrix_rank(M, tol=tol))
    return rank == k