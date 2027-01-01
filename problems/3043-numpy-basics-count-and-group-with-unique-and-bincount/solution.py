import numpy as np


def value_counts(x):
    """Return {value: count} with the values in ascending order."""
    values, counts = np.unique(x, return_counts=True)

    return {
        value.item(): count.item()
        for value, count in zip(values, counts)
    }


def group_sums(values, groups, n_groups):
    """Return the sum of the values in each group."""
    return np.bincount(
        groups,
        weights=values,
        minlength=n_groups
    ).astype(float)


def group_means(values, groups, n_groups):
    """Return the mean of the values in each group, 0 for empty groups."""
    sums = group_sums(values, groups, n_groups)

    counts = np.bincount(groups, minlength=n_groups)

    return np.divide(
        sums,
        counts,
        out=np.zeros(n_groups, dtype=float),
        where=counts != 0
    )