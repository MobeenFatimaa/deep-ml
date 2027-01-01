import numpy as np


def sort_rows_by(X, col, descending=False):
    """Return the rows of X sorted by one column, ties in original order."""
    order = np.argsort(X[:, col], kind='stable')

    if descending:
        order = np.argsort(-X[:, col], kind='stable')

    return X[order]


def top_k(scores, k):
    """Return the positions of the k largest scores, largest first."""
    order = np.argsort(-scores, kind='stable')

    return order[:k]


def ranks(scores):
    """Return the rank of each score, 0 for the largest."""
    order = np.argsort(-scores, kind='stable')

    rank = np.empty(len(scores), dtype=int)
    rank[order] = np.arange(len(scores))

    return rank