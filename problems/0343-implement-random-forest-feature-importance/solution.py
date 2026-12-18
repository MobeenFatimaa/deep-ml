def random_forest_feature_importance(trees: list, n_features: int) -> list:
    """
    Calculate feature importance from a random forest using Mean Decrease in Impurity.
    """
    if n_features <= 0:
        return []

    importances = [0.0] * n_features

    for tree in trees:
        if not tree:
            continue
        for split in tree:
            feature_idx = split.get("feature_index")
            decrease = split.get("impurity_decrease", 0.0)
            if feature_idx is not None and 0 <= feature_idx < n_features:
                importances[feature_idx] += float(decrease)

    total = sum(importances)
    if total == 0.0:
        return importances

    return [score / total for score in importances]