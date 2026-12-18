import numpy as np


def fit_gmm_1d(X, K, initial_means, initial_variances, initial_weights, n_iterations):
    """
    Fit a 1D Gaussian Mixture Model using the EM algorithm.

    Args:
        X: List of data points
        K: Number of mixture components
        initial_means: List of initial means for each component
        initial_variances: List of initial variances for each component
        initial_weights: List of initial mixture weights (should sum to 1)
        n_iterations: Number of EM iterations to run

    Returns:
        Dictionary with 'means', 'variances', 'weights' as lists rounded to 4 decimals
    """
    x = np.asarray(X, dtype=float).reshape(-1)
    n = x.shape[0]
    if n == 0:
        raise ValueError("X must be non-empty")

    eps = 1e-6
    means = np.asarray(initial_means, dtype=float).copy()
    variances = np.maximum(np.asarray(initial_variances, dtype=float).copy(), eps)
    weights = np.asarray(initial_weights, dtype=float).copy()
    weights = weights / np.sum(weights)

    for _ in range(n_iterations):
        # E-step: compute responsibilities in log space
        log_prob = -0.5 * (
            np.log(2.0 * np.pi)
            + np.log(variances)[None, :]
            + ((x[:, None] - means[None, :]) ** 2) / variances[None, :]
        )
        log_weights = np.log(np.maximum(weights, 1e-12))[None, :]
        log_joint = log_weights + log_prob

        max_log = np.max(log_joint, axis=1, keepdims=True)
        log_sum_exp = max_log + np.log(np.sum(np.exp(log_joint - max_log), axis=1, keepdims=True))
        resp = np.exp(log_joint - log_sum_exp)  # shape (n, K)

        # M-step: update weights, means, and variances
        nk = np.sum(resp, axis=0)  # shape (K,)
        active = nk > 1e-12

        weights = np.where(active, nk / n, weights)
        weights = weights / np.sum(weights)

        new_means = np.where(active, np.sum(resp * x[:, None], axis=0) / np.maximum(nk, 1e-12), means)
        diff_sq = (x[:, None] - new_means[None, :]) ** 2
        new_vars = np.where(
            active,
            np.sum(resp * diff_sq, axis=0) / np.maximum(nk, 1e-12),
            variances,
        )

        means = new_means
        variances = np.maximum(new_vars, eps)

    return {
        "means": [round(float(v), 4) for v in means],
        "variances": [round(float(v), 4) for v in variances],
        "weights": [round(float(v), 4) for v in weights],
    }