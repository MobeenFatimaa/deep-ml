import numpy as np

def davies_bouldin_index(X, labels):
    """
    Calculate the Davies-Bouldin Index for clustering evaluation.
    """

    # Get unique cluster labels
    clusters = np.unique(labels)
    n_clusters = len(clusters)

    # Handle single-cluster case
    if n_clusters <= 1:
        return 0.0

    centroids = []
    scatters = []

    # Calculate centroid and scatter for each cluster
    for cluster in clusters:
        points = X[labels == cluster]

        # Calculate cluster centroid
        centroid = np.mean(points, axis=0)
        centroids.append(centroid)

        # Calculate average distance from points to centroid
        scatter = np.mean(np.linalg.norm(points - centroid, axis=1))
        scatters.append(scatter)

    centroids = np.array(centroids)
    scatters = np.array(scatters)

    # Calculate distances between cluster centroids
    centroid_distances = np.linalg.norm(
        centroids[:, np.newaxis] - centroids[np.newaxis, :],
        axis=2
    )

    # Calculate similarity ratios
    ratios = (scatters[:, np.newaxis] + scatters[np.newaxis, :]) / np.maximum(
        centroid_distances, 1e-10
    )

    # Ignore comparisons of clusters with themselves
    np.fill_diagonal(ratios, -np.inf)

    # Find maximum similarity ratio for each cluster
    max_ratios = np.max(ratios, axis=1)

    # Calculate Davies-Bouldin Index
    dbi = np.mean(max_ratios)

    return round(float(dbi), 4)