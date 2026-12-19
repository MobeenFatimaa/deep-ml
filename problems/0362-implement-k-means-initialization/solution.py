import numpy as np


def kmeans_plus_plus_init(X: np.ndarray, k: int, seed: int = None) -> np.ndarray:
    """
    Initialize k centroids using the K-Means++ algorithm.

    Args:
        X: Data points of shape (n_samples, n_features)
        k: Number of centroids to initialize
        seed: Random seed for reproducibility

    Returns:
        Centroids of shape (k, n_features)
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be a 2D array, got shape {X_arr.shape}.")

    n_samples, n_features = X_arr.shape
    if n_samples == 0 or k <= 0:
        return np.empty((0, n_features), dtype=np.float64)

    if seed is not None:
        np.random.seed(seed)

    centroids = np.empty((k, n_features), dtype=np.float64)

    # 1. Choose the first centroid uniformly at random
    first_idx = np.random.randint(0, n_samples)
    centroids[0] = X_arr[first_idx]

    # Track squared distance from each point to its nearest chosen centroid
    min_dist_sq = np.sum((X_arr - centroids[0]) ** 2, axis=1)

    # 2. Choose remaining centroids with probability proportional to D(x)^2
    for i in range(1, k):
        total = np.sum(min_dist_sq)
        if total == 0.0:
            probs = np.full(n_samples, 1.0 / n_samples, dtype=np.float64)
        else:
            probs = min_dist_sq / total

        next_idx = np.random.choice(n_samples, p=probs)
        centroids[i] = X_arr[next_idx]

        # Update nearest squared distances using only the newly added centroid
        new_dist_sq = np.sum((X_arr - centroids[i]) ** 2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, new_dist_sq)

    return centroids