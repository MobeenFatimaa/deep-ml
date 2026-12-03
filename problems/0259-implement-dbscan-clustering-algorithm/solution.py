import numpy as np

def dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """
    Implement DBSCAN clustering algorithm.
    """

    n_samples = X.shape[0]

    # Initialize all points as noise
    labels = np.full(n_samples, -1, dtype=int)

    # Calculate Euclidean distance matrix
    distances = np.sqrt(np.sum((X[:, np.newaxis] - X[np.newaxis, :]) ** 2, axis=2))

    # Find neighbors within eps distance
    neighbors = [np.where(distances[i] <= eps)[0].tolist() for i in range(n_samples)]

    cluster_id = 0

    # Visit each point
    for i in range(n_samples):

        # Skip already assigned points
        if labels[i] != -1:
            continue

        # Check if point is a core point
        if len(neighbors[i]) < min_samples:
            continue

        # Start a new cluster
        labels[i] = cluster_id
        queue = list(neighbors[i])
        visited = set()

        # Expand the cluster
        while queue:
            point = queue.pop(0)

            if point in visited:
                continue

            visited.add(point)

            # Assign unclassified points to current cluster
            if labels[point] == -1:
                labels[point] = cluster_id

            # Expand only if the point is a core point
            if len(neighbors[point]) >= min_samples:
                for neighbor in neighbors[point]:
                    if labels[neighbor] == -1:
                        queue.append(neighbor)

        cluster_id += 1

    return labels