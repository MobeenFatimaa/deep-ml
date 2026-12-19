import numpy as np


def _double_center_distances(X: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distances and apply Székely-Rizzo double centering."""
    X_2d = np.asarray(X, dtype=np.float64)
    if X_2d.ndim == 1:
        X_2d = X_2d[:, np.newaxis]

    # Pairwise Euclidean distance matrix: shape (n, n)
    diff = X_2d[:, np.newaxis, :] - X_2d[np.newaxis, :, :]
    dist = np.linalg.norm(diff, axis=-1)

    # Double centering: A_ij = d_ij - mean_i - mean_j + mean_all
    row_mean = dist.mean(axis=1, keepdims=True)
    col_mean = dist.mean(axis=0, keepdims=True)
    grand_mean = dist.mean()
    return dist - row_mean - col_mean + grand_mean


def distance_correlation_squared(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Compute squared distance correlation (dcor^2) between X and Y.

    Args:
        X: Array of shape (n_samples,) or (n_samples, n_features)
        Y: Array of shape (n_samples,) or (n_samples, n_features)

    Returns:
        dcor^2 value in [0, 1]
    """
    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)

    if X_arr.shape[0] != Y_arr.shape[0]:
        raise ValueError(
            f"X and Y must have the same number of samples, got {X_arr.shape[0]} and {Y_arr.shape[0]}."
        )
    if X_arr.shape[0] < 2:
        return 0.0

    A = _double_center_distances(X_arr)
    B = _double_center_distances(Y_arr)

    # Note: 1/n^2 cancels in the ratio, so mean(A * B) is proportional to dcov^2(X, Y)
    dcov2_xy = np.mean(A * B)
    dcov2_xx = np.mean(A * A)
    dcov2_yy = np.mean(B * B)

    denom = np.sqrt(dcov2_xx * dcov2_yy)
    if denom <= 0.0 or np.isclose(denom, 0.0, atol=1e-15):
        return 0.0

    dcor2 = dcov2_xy / denom
    return float(np.clip(dcor2, 0.0, 1.0))