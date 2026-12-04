import numpy as np


def _clean_rounded(value, decimals=4):
    rounded = round(float(value), decimals)
    return 0.0 if rounded == 0.0 else rounded


def _validate_symmetric(S, tol=1e-9):
    if not isinstance(S, list) or len(S) == 0:
        raise ValueError("S must be a non-empty square matrix")

    n = len(S)
    for row in S:
        if not isinstance(row, list) or len(row) != n:
            raise ValueError("S must be a non-empty square matrix")

    A = np.array(S, dtype=float)
    for i in range(n):
        for j in range(n):
            if abs(float(A[i, j]) - float(A[j, i])) > tol:
                raise ValueError("S must be symmetric within tolerance")

    return A, n


def _raw_leading_minors(A, n):
    return [float(np.linalg.det(A[:k, :k])) for k in range(1, n + 1)]


def _raw_elimination_pivots(A, n, tol=1e-9):
    U = A.copy()
    pivots = []

    for k in range(n):
        pk = float(U[k, k])
        pivots.append(pk)
        if abs(pk) <= tol:
            break
        for i in range(k + 1, n):
            factor = float(U[i, k]) / pk
            U[i, k:] = U[i, k:] - factor * U[k, k:]

    return pivots


def leading_minors(S, tol=1e-9):
    """Determinants of the upper-left k x k blocks, k = 1..n, rounded to 4 decimals."""
    A, n = _validate_symmetric(S, tol)
    return [_clean_rounded(d) for d in _raw_leading_minors(A, n)]


def elimination_pivots(S, tol=1e-9):
    """Pivots of elimination without row exchanges, stopping at a zero pivot; rounded to 4 decimals."""
    A, n = _validate_symmetric(S, tol)
    return [_clean_rounded(p) for p in _raw_elimination_pivots(A, n, tol)]


def definiteness_three_ways(S, tol=1e-9):
    """Dict with by_minors, by_pivots, by_eigenvalues (bools) and the eigenvalue verdict."""
    A, n = _validate_symmetric(S, tol)
    minors = _raw_leading_minors(A, n)
    pivots = _raw_elimination_pivots(A, n, tol)
    eigvals = np.linalg.eigvalsh(A)

    by_minors = bool(all(d > tol for d in minors))
    by_pivots = bool(len(pivots) == n and all(p > tol for p in pivots))
    by_eigenvalues = bool(all(float(ev) > tol for ev in eigvals))

    if by_eigenvalues:
        verdict = "positive definite"
    elif all(float(ev) >= -tol for ev in eigvals):
        verdict = "positive semidefinite"
    else:
        verdict = "not positive semidefinite"

    return {
        "by_minors": by_minors,
        "by_pivots": by_pivots,
        "by_eigenvalues": by_eigenvalues,
        "verdict": verdict,
    }