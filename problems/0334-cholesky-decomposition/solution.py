import numpy as np

def cholesky_decomposition(A):
    """
    Perform Cholesky decomposition on a symmetric positive-definite matrix.
    """
    try:
        M = np.asarray(A, dtype=float)
    except (ValueError, TypeError):
        return -1

    if M.ndim != 2 or M.size == 0 or M.shape[0] != M.shape[1]:
        return -1

    n = M.shape[0]
    if not np.allclose(M, M.T, atol=1e-8):
        return -1

    L = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1):
            dot_prev = float(np.dot(L[i, :j], L[j, :j]))

            if i == j:
                val = M[i, i] - dot_prev
                if val <= 1e-12:
                    return -1
                L[i, i] = np.sqrt(val)
            else:
                if L[j, j] == 0.0:
                    return -1
                L[i, j] = (M[i, j] - dot_prev) / L[j, j]

    return L.tolist()