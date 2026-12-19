import numpy as np


def explained_variance_ratio(X):
    """
    Calculate the explained variance ratio for PCA.

    Args:
        X: Data matrix of shape (n_samples, n_features)

    Returns:
        List of explained variance ratios sorted in descending order
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be a 2D array, got shape {X_arr.shape}.")

    n_samples, _ = X_arr.shape
    if n_samples < 2:
        return []

    # 1. Center features
    X_centered = X_arr - np.mean(X_arr, axis=0, keepdims=True)

    # 2. Unbiased covariance matrix (divide by n - 1)
    cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)

    # 3. Eigenvalues of symmetric covariance matrix (ascending order)
    eigenvalues = np.linalg.eigvalsh(cov_matrix)

    # Guard against tiny negative eigenvalues from floating-point rounding
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    # 4. Sort descending and compute ratios
    eigenvalues_sorted = eigenvalues[::-1]
    total_variance = np.sum(eigenvalues_sorted)
    if total_variance == 0.0:
        return [0.0] * len(eigenvalues_sorted)

    ratios = eigenvalues_sorted / total_variance
    return ratios.tolist()