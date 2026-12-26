import numpy as np


def gmm_e_step(
    X: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
    mixing_coeffs: np.ndarray,
) -> np.ndarray:
    """
    Compute the E-step of Gaussian Mixture Model.

    Args:
        X: Data points of shape (n_samples,)
        means: Component means of shape (n_components,)
        variances: Component variances of shape (n_components,)
        mixing_coeffs: Mixing coefficients of shape (n_components,)

    Returns:
        Responsibility matrix of shape (n_samples, n_components)
    """
    X = np.asarray(X, dtype=np.float64)[:, None]  # (n_samples, 1)
    means = np.asarray(means, dtype=np.float64)[None, :]  # (1, n_components)
    variances = np.asarray(variances, dtype=np.float64)[None, :]  # (1, n_components)
    mixing_coeffs = np.asarray(mixing_coeffs, dtype=np.float64)[None, :]  # (1, n_components)

    # Log Gaussian PDF: -0.5 * (log(2*pi*var) + (x - mean)^2 / var)
    log_gauss = -0.5 * (
        np.log(2.0 * np.pi * variances) + ((X - means) ** 2) / variances
    )
    log_pi = np.log(np.clip(mixing_coeffs, 1e-300, None))
    log_weighted = log_gauss + log_pi  # (n_samples, n_components)

    # Log-sum-exp normalization per sample (row)
    max_log = np.max(log_weighted, axis=1, keepdims=True)
    log_norm = max_log + np.log(
        np.sum(np.exp(log_weighted - max_log), axis=1, keepdims=True)
    )

    responsibilities = np.exp(log_weighted - log_norm)
    return responsibilities