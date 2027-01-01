import numpy as np


def center_rows(X):
    """Subtract each row's mean from that row."""
    row_means = np.mean(X, axis=1, keepdims=True)

    return X - row_means


def row_shares(X):
    """Divide each entry by the sum of its row; zero rows stay zero."""
    row_sums = np.sum(X, axis=1, keepdims=True)

    row_sums = np.where(row_sums == 0, 1, row_sums)

    return X / row_sums


def scale_columns(X):
    """Scale each column to [0, 1]; constant columns become zero."""
    col_min = np.min(X, axis=0, keepdims=True)
    col_max = np.max(X, axis=0, keepdims=True)

    col_range = col_max - col_min
    col_range = np.where(col_range == 0, 1, col_range)

    return (X - col_min) / col_range