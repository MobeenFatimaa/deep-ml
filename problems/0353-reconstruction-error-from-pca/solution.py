import numpy as np


def pca_reconstruction_error(X: np.ndarray, n_components: int) -> float:
    """
    Compute the mean squared reconstruction error from PCA.

    Args:
        X: Data matrix of shape (n_samples, n_features)
        n_components: Number of principal components to keep

    Returns:
        The mean squared reconstruction error (float)
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be a 2D array, got shape {X_arr.shape}.")

    n_samples, n_features = X_arr.shape
    if n_samples == 0 or n_features == 0:
        return 0.0
    if not (0 <= n_components <= n_features):
        raise ValueError(
            f"n_components must be in [0, {n_features}], got {n_components}."
        )

    # 1. Center the data
    mean = np.mean(X_arr, axis=0, keepdims=True)
    X_centered = X_arr - mean

    if n_components == 0:
        return float(np.mean(X_centered ** 2))

    # 2. Population covariance matrix (divide by n)
    cov = (X_centered.T @ X_centered) / n_samples

    # 3. Eigenvalues and eigenvectors (ascending -> descending)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(eigenvalues)[::-1]
    W_k = eigenvectors[:, idx[:n_components]]

    # 4-6. Project and reconstruct
    Z = X_centered @ W_k
    X_reconstructed = Z @ W_k.T + mean

    # 7. Mean Squared Error over all entries
    mse = np.mean((X_arr - X_reconstructed) ** 2)
    return float(mse)