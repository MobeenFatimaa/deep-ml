import numpy as np


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Calculate the Silhouette Score for clustering evaluation.

    X: shape (n_samples, n_features) - data points
    labels: shape (n_samples,) - cluster label for each point

    Returns: silhouette score (float between -1 and 1)
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)

    n_samples = X.shape[0]
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)

    if n_samples == 0 or n_clusters <= 1 or n_clusters >= n_samples:
        return 0.0

    # Pairwise Euclidean distance matrix of shape (n_samples, n_samples)
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    dist_matrix = np.linalg.norm(diff, axis=2)

    s = np.zeros(n_samples, dtype=np.float64)
    cluster_masks = {c: (labels == c) for c in unique_labels}

    for i in range(n_samples):
        c_i = labels[i]
        same_mask = cluster_masks[c_i].copy()
        same_mask[i] = False  # Exclude self from intra-cluster distances

        n_same = int(np.sum(same_mask))
        if n_same == 0:
            s[i] = 0.0
            continue

        a_i = float(np.mean(dist_matrix[i, same_mask]))

        b_i = np.inf
        for c_other, other_mask in cluster_masks.items():
            if c_other == c_i:
                continue
            mean_other = float(np.mean(dist_matrix[i, other_mask]))
            if mean_other < b_i:
                b_i = mean_other

        denom = max(a_i, b_i)
        s[i] = 0.0 if denom == 0.0 else (b_i - a_i) / denom

    return round(float(np.mean(s)), 4)