import numpy as np

def compute_null_space(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """
    Compute an orthonormal basis for the null space (kernel) of matrix A
    using SVD.
    """
    M = np.array(A, dtype=float, copy=False)
    if M.ndim != 2:
        raise ValueError("A must be a 2D array")

    m, n = M.shape
    if n == 0:
        return np.empty((0, 0), dtype=float)
    if m == 0:
        return np.eye(n, dtype=float)

    # Vt has shape (n, n); s has shape (min(m, n),)
    _, s, Vt = np.linalg.svd(M, full_matrices=True)

    # Singular values within `tol` correspond to null-space directions
    null_mask = np.zeros(n, dtype=bool)
    null_mask[: len(s)] = s <= tol
    null_mask[len(s) :] = True  # Extra right singular vectors when m < n

    null_basis = Vt[null_mask].T
    if null_basis.size == 0:
        return np.empty((n, 0), dtype=float)

    return null_basis