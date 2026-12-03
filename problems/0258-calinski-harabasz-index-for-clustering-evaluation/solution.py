import numpy as np

def calinski_harabasz_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute the Calinski-Harabasz Index for clustering evaluation.
    """

    # Get unique clusters
    clusters = np.unique(labels)

    n = len(X)
    k = len(clusters)

    # Handle edge cases
    if k <= 1 or k == n:
        return 0.0

    # Calculate global centroid
    overall_mean = np.mean(X, axis=0)

    W = 0.0  # Within-cluster dispersion
    B = 0.0  # Between-cluster dispersion

    for cluster in clusters:

        # Get points belonging to the current cluster
        cluster_points = X[labels == cluster]

        # Calculate cluster size and centroid
        n_c = len(cluster_points)
        centroid = np.mean(cluster_points, axis=0)

        # Calculate within-cluster dispersion
        W += np.sum((cluster_points - centroid) ** 2)

        # Calculate between-cluster dispersion
        B += n_c * np.sum((centroid - overall_mean) ** 2)

    # Avoid division by zero
    if W == 0:
        return 0.0

    # Calculate Calinski-Harabasz score
    score = (B / (k - 1)) / (W / (n - k))

    return float(score)