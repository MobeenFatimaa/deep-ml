import numpy as np


def _normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / max(float(norm), eps)


def spectral_normalization(W, num_iters=10, u_init=None):
    """
    Apply spectral normalization to a weight matrix using power iteration.

    Args:
        W: Weight matrix of shape (m, n)
        num_iters: Number of power iteration steps
        u_init: Optional initial vector of shape (m,)

    Returns:
        Tuple of (W_sn, sigma):
            W_sn: Spectrally normalized weight matrix
            sigma: Estimated spectral norm (largest singular value)
    """
    W_arr = np.asarray(W, dtype=np.float64)
    if W_arr.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix W, got shape {W_arr.shape}")
    if num_iters < 0:
        raise ValueError(f"num_iters must be non-negative, got {num_iters}")

    m, n = W_arr.shape

    if u_init is None:
        np.random.seed(0)
        u = np.random.randn(m)
    else:
        u = np.asarray(u_init, dtype=np.float64).copy()
        if u.shape != (m,):
            raise ValueError(f"Expected u_init of shape ({m},), got {u.shape}")

    u = _normalize(u)
    v = np.zeros(n, dtype=np.float64)

    for _ in range(num_iters):
        v = _normalize(W_arr.T @ u)
        u = _normalize(W_arr @ v)

    if num_iters == 0:
        v = _normalize(W_arr.T @ u)

    sigma = float(u @ (W_arr @ v))
    if sigma == 0.0:
        W_sn = W_arr.copy()
    else:
        W_sn = W_arr / sigma

    return W_sn, sigma