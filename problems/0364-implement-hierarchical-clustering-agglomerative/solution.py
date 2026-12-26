import numpy as np


def agglomerative_clustering(
    X: list, n_clusters: int, linkage: str = "single"
) -> list:
    """
    Perform agglomerative hierarchical clustering.

    Args:
        X: Data points, shape (n_samples, n_features)
        n_clusters: Number of clusters to form
        linkage: 'single', 'complete', or 'average'

    Returns:
        List of cluster labels for each sample
    """
    if linkage not in {"single", "complete", "average"}:
        raise ValueError(f"Unsupported linkage: {linkage}")

    points = np.asarray(X, dtype=np.float64)
    n_samples = points.shape[0]

    if n_samples == 0:
        return []
    if n_clusters >= n_samples:
        return list(range(n_samples))

    # Precompute pairwise Euclidean distance matrix
    diff = points[:, None, :] - points[None, :, :]
    point_dist = np.linalg.norm(diff, axis=-1)

    # Active clusters mapped by their original/smallest cluster index
    clusters: dict[int, list[int]] = {i: [i] for i in range(n_samples)}

    def cluster_distance(idx_a: int, idx_b: int) -> float:
        members_a = clusters[idx_a]
        members_b = clusters[idx_b]
        sub = point_dist[np.ix_(members_a, members_b)]
        if linkage == "single":
            return float(np.min(sub))
        if linkage == "complete":
            return float(np.max(sub))
        return float(np.mean(sub))

    while len(clusters) > n_clusters:
        active_ids = sorted(clusters.keys())
        best_dist = float("inf")
        best_pair = (-1, -1)

        # Because active_ids is sorted and i < j, the first strict improvement
        # naturally satisfies tie-breaking: smallest first index, then smallest second.
        for idx_i in range(len(active_ids)):
            i = active_ids[idx_i]
            for idx_j in range(idx_i + 1, len(active_ids)):
                j = active_ids[idx_j]
                d = cluster_distance(i, j)
                if d < best_dist:
                    best_dist = d
                    best_pair = (i, j)

        keep_id, remove_id = best_pair
        clusters[keep_id].extend(clusters[remove_id])
        clusters[keep_id].sort()
        del clusters[remove_id]

    # Map remaining cluster IDs in sorted order to labels 0, 1, ..., n_clusters - 1
    sorted_remaining = sorted(clusters.keys())
    id_to_label = {cid: label for label, cid in enumerate(sorted_remaining)}

    labels = [0] * n_samples
    for cid, members in clusters.items():
        label = id_to_label[cid]
        for sample_idx in members:
            labels[sample_idx] = label

    return labels