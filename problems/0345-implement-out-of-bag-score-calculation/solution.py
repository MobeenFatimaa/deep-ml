from collections import Counter
import numpy as np


def calculate_oob_score(
    n_samples: int,
    bootstrap_indices: list,
    predictions: list,
    y_true: list,
) -> float:
    """
    Calculate the Out-of-Bag (OOB) accuracy score for a bagging ensemble.

    Args:
        n_samples: Total number of samples in the dataset.
        bootstrap_indices: List of lists containing indices used to train each estimator.
        predictions: List of lists containing predictions from each estimator for all samples.
        y_true: True labels for all samples.

    Returns:
        OOB accuracy score as a float (0.0 if no samples have any OOB predictions).
    """
    if n_samples == 0 or not bootstrap_indices:
        return 0.0

    oob_votes: list[list] = [[] for _ in range(n_samples)]
    all_indices = set(range(n_samples))

    for boot_idx, est_preds in zip(bootstrap_indices, predictions):
        oob_indices = all_indices.difference(boot_idx)
        for i in oob_indices:
            oob_votes[i].append(est_preds[i])

    correct = 0
    evaluated = 0

    for i, votes in enumerate(oob_votes):
        if not votes:
            continue
        # Majority vote; Counter.most_common(1) handles ints, strings, and general labels
        majority_pred = Counter(votes).most_common(1)[0][0]
        if majority_pred == y_true[i]:
            correct += 1
        evaluated += 1

    if evaluated == 0:
        return 0.0

    return float(correct / evaluated)