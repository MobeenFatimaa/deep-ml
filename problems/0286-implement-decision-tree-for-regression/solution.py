import numpy as np


def _mse(y: np.ndarray) -> float:
    """Compute Mean Squared Error for a 1D target array."""
    if y.size == 0:
        return 0.0
    mean_y = np.mean(y)
    return float(np.mean((y - mean_y) ** 2))


def decision_tree_regressor(X_train, y_train, X_test, max_depth=2, min_samples_split=2):
    """
    Build a decision tree for regression and predict on test data.

    Args:
        X_train: Training features, shape (n_samples, n_features)
        y_train: Training targets, shape (n_samples,)
        X_test: Test features, shape (m_samples, n_features)
        max_depth: Maximum depth of the tree
        min_samples_split: Minimum samples required to split a node

    Returns:
        List of predictions for X_test, rounded to 4 decimal places
    """
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64)
    X_test_arr = np.asarray(X_test, dtype=np.float64)

    n_features = X_arr.shape[1]

    def build_tree(X: np.ndarray, y: np.ndarray, depth: int) -> dict:
        n_samples = y.shape[0]
        leaf_value = float(np.mean(y))

        if (
            depth >= max_depth
            or n_samples < min_samples_split
            or np.unique(y).size <= 1
        ):
            return {"is_leaf": True, "value": leaf_value}

        parent_mse = _mse(y)
        best_gain = 0.0
        best_split = None

        for feat_idx in range(n_features):
            col = X[:, feat_idx]
            unique_vals = np.unique(col)
            if unique_vals.size < 2:
                continue

            thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0
            for thresh in thresholds:
                left_mask = col <= thresh
                right_mask = ~left_mask

                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue

                weighted_child_mse = (
                    n_left * _mse(y[left_mask]) + n_right * _mse(y[right_mask])
                ) / n_samples
                gain = parent_mse - weighted_child_mse

                if gain > best_gain:
                    best_gain = gain
                    best_split = (feat_idx, float(thresh), left_mask, right_mask)

        if best_split is None or best_gain <= 0.0:
            return {"is_leaf": True, "value": leaf_value}

        feat_idx, thresh, left_mask, right_mask = best_split
        return {
            "is_leaf": False,
            "feature": feat_idx,
            "threshold": thresh,
            "left": build_tree(X[left_mask], y[left_mask], depth + 1),
            "right": build_tree(X[right_mask], y[right_mask], depth + 1),
        }

    def predict_one(row: np.ndarray, node: dict) -> float:
        while not node["is_leaf"]:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["value"]

    if X_test_arr.size == 0:
        return []

    root = build_tree(X_arr, y_arr, depth=0)
    preds = [predict_one(row, root) for row in X_test_arr]
    return [round(float(p), 4) for p in preds]