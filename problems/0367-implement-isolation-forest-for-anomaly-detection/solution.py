import math
import numpy as np


def _c_factor(m: int) -> float:
    if m <= 1:
        return 0.0
    euler_gamma = 0.5772156649
    return 2.0 * (math.log(m - 1) + euler_gamma) - (2.0 * (m - 1)) / m


def isolation_forest(
    X: np.ndarray, n_trees: int, sample_size: int, random_state: int = 42
) -> np.ndarray:
    """
    Implement Isolation Forest for anomaly detection.

    Parameters:
        X: 2D numpy array of shape (n_samples, n_features)
        n_trees: Number of isolation trees to build
        sample_size: Number of samples to use for building each tree
        random_state: Random seed for reproducibility

    Returns:
        scores: 1D numpy array of anomaly scores (higher = more anomalous)
    """
    X = np.asarray(X, dtype=np.float64)
    n_samples, n_features = X.shape

    if n_samples == 0 or n_trees == 0:
        return np.zeros(n_samples, dtype=np.float64)

    np.random.seed(random_state)

    sub_size = min(sample_size, n_samples)
    max_depth = math.ceil(math.log2(max(sample_size, 2)))

    def build_tree(data: np.ndarray, depth: int) -> dict:
        m = data.shape[0]
        if depth >= max_depth or m <= 1:
            return {"is_leaf": True, "size": m}

        feature = int(np.random.randint(n_features))
        col = data[:, feature]
        feat_min = float(np.min(col))
        feat_max = float(np.max(col))

        if feat_min == feat_max:
            return {"is_leaf": True, "size": m}

        split = float(np.random.uniform(feat_min, feat_max))
        left_mask = col < split
        right_mask = ~left_mask

        return {
            "is_leaf": False,
            "feature": feature,
            "split": split,
            "left": build_tree(data[left_mask], depth + 1),
            "right": build_tree(data[right_mask], depth + 1),
        }

    def path_length(x: np.ndarray, node: dict, depth: int) -> float:
        if node["is_leaf"]:
            return float(depth) + _c_factor(node["size"])
        if x[node["feature"]] < node["split"]:
            return path_length(x, node["left"], depth + 1)
        return path_length(x, node["right"], depth + 1)

    trees = []
    for _ in range(n_trees):
        idx = np.random.choice(n_samples, size=sub_size, replace=False)
        trees.append(build_tree(X[idx], depth=0))

    path_lengths = np.zeros(n_samples, dtype=np.float64)
    for i in range(n_samples):
        total = sum(path_length(X[i], tree, depth=0) for tree in trees)
        path_lengths[i] = total / n_trees

    c_norm = _c_factor(sample_size)
    if c_norm == 0.0:
        c_norm = 1.0

    scores = np.power(2.0, -path_lengths / c_norm)
    return scores