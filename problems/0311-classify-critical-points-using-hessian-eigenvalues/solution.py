import numpy as np


def classify_critical_point(hessian: np.ndarray, tol: float = 1e-10):
    """
    Classify a critical point using the eigenvalues of an n x n Hessian matrix.

    Returns:
        -1: local minimum (all eigenvalues strictly positive)
         1: local maximum (all eigenvalues strictly negative)
         0: saddle point (mixed signs)
      None: inconclusive (at least one eigenvalue within `tol` of zero)
    """
    H = np.asarray(hessian, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("hessian must be a square 2D matrix.")

    H_sym = 0.5 * (H + H.T)
    eigvals = np.linalg.eigvalsh(H_sym)

    if np.any(np.abs(eigvals) <= tol):
        return None
    if np.all(eigvals > tol):
        return -1
    if np.all(eigvals < -tol):
        return 1
    return 0