import numpy as np


def gmm_m_step(X, gamma):
    """
    Perform the M-step of the EM algorithm for Gaussian Mixture Model.

    Args:
        X: Data points, shape (N, D)
        gamma: Responsibilities from E-step, shape (N, K)

    Returns:
        tuple: (means, covariances, mixing_coeffs)
            - means: Updated component means, shape (K, D)
            - covariances: Updated component covariances, shape (K, D, D)
            - mixing_coeffs: Updated mixing coefficients, shape (K,)
    """
    X = np.asarray(X, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)

    N, D = X.shape
    _, K = gamma.shape

    # Effective number of samples per component: (K,)
    N_k = np.sum(gamma, axis=0)

    # Mixing coefficients: (K,)
    mixing_coeffs = N_k / N

    # Avoid division by zero if a component is completely empty
    safe_N_k = np.where(N_k > 0.0, N_k, 1.0)

    # Means: (K, D)
    means = (gamma.T @ X) / safe_N_k[:, None]

    # Covariances: (K, D, D)
    covariances = np.zeros((K, D, D), dtype=np.float64)
    for k in range(K):
        if N_k[k] > 0.0:
            diff = X - means[k]  # (N, D)
            weighted_diff = diff * gamma[:, k : k + 1]  # (N, D)
            covariances[k] = (weighted_diff.T @ diff) / N_k[k]

    return means, covariances, mixing_coeffs