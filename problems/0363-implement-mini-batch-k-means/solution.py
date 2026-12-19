import numpy as np


def mini_batch_kmeans(
    X: np.ndarray,
    k: int,
    batch_size: int,
    max_iters: int,
    seed: int = 42,
) -> list:
    """
    Perform Mini-Batch K-Means clustering with per-centroid learning rates.

    Args:
        X: Data points of shape (n_samples, n_features)
        k: Number of clusters
        batch_size: Size of each mini-batch
        max_iters: Number of iterations
        seed: Random seed for reproducibility

    Returns:
        List of k centroids, each centroid is a list of coordinates rounded to 4 decimals
    """
    X_arr = np.asarray(X, dtype=np.float64)
    n_samples, n_features = X_arr.shape

    np.random.seed(seed)

    init_idx = np.random.choice(n_samples, k, replace=False)
    centroids = X_arr[init_idx].astype(np.float64, copy=True)
    counts = np.zeros(k, dtype=np.int64)

    for _ in range(max_iters):
        batch_idx = np.random.choice(n_samples, batch_size, replace=False)
        batch = X_arr[batch_idx]

        # Squared Euclidean distances using centroids frozen at start of iteration
        diff = batch[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        dist_sq = np.sum(diff ** 2, axis=-1)
        assignments = np.argmin(dist_sq, axis=1)

        # Sequential per-centroid updates in batch order
        for x, c in zip(batch, assignments):
            counts[c] += 1
            eta = 1.0 / counts[c]
            centroids[c] = (1.0 - eta) * centroids[c] + eta * x

    return np.round(centroids, 4).tolist()