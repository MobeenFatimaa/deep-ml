from typing import List, Tuple
import math


def train_paris_model(
    features: List[List[float]],
    targets: List[float],
    cluster_ids: List[int],
    n_clusters: int,
) -> Tuple[List[float], List[List[float]]]:
    """
    Train Paris-style decentralized model.
    """
    dim = len(features[0]) if features else 0

    target_sums = [0.0] * n_clusters
    feature_sums = [[0.0] * dim for _ in range(n_clusters)]
    counts = [0] * n_clusters

    for feat, target, cid in zip(features, targets, cluster_ids):
        if 0 <= cid < n_clusters:
            counts[cid] += 1
            target_sums[cid] += float(target)
            for j in range(dim):
                feature_sums[cid][j] += float(feat[j])

    expert_predictions: List[float] = []
    router_centroids: List[List[float]] = []

    for c in range(n_clusters):
        cnt = counts[c]
        if cnt == 0:
            expert_predictions.append(0.0)
            router_centroids.append([0.0] * dim)
        else:
            expert_predictions.append(target_sums[c] / cnt)
            router_centroids.append([feature_sums[c][j] / cnt for j in range(dim)])

    return expert_predictions, router_centroids


def paris_inference(
    feature: List[float],
    expert_predictions: List[float],
    router_centroids: List[List[float]],
    strategy: str = "top1",
) -> float:
    """
    Run inference with trained Paris model.
    """
    eps = 1e-8
    distances = [
        math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(feature, centroid)))
        for centroid in router_centroids
    ]

    if strategy == "top1":
        best_c = 0
        best_dist = distances[0]
        for c in range(1, len(distances)):
            if distances[c] < best_dist:
                best_dist = distances[c]
                best_c = c
        return round(float(expert_predictions[best_c]), 2)

    if strategy == "weighted":
        inv_dists = [1.0 / (d + eps) for d in distances]
        total_weight = sum(inv_dists)
        pred = sum(
            (w / total_weight) * float(p)
            for w, p in zip(inv_dists, expert_predictions)
        )
        return round(pred, 2)

    raise ValueError(f"Unknown strategy: {strategy!r}")