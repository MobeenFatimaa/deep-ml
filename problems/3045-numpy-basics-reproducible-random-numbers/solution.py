import numpy as np


def noisy_line(n, slope, intercept, noise, seed):
    """Return (x, y) with y on a line plus normal errors."""
    rng = np.random.default_rng(seed)

    x = rng.uniform(0, 1, n)
    errors = rng.normal(0, noise, n)

    y = slope * x + intercept + errors

    return x, y


def shuffle_together(X, y, seed):
    """Return X and y reordered by the same random permutation."""
    rng = np.random.default_rng(seed)

    permutation = rng.permutation(len(y))

    X_new = X[permutation]
    y_new = y[permutation]

    return X_new, y_new


def bootstrap_means(x, n_samples, seed):
    """Return the mean of each of n_samples samples with replacement."""
    rng = np.random.default_rng(seed)

    n = len(x)

    indices = rng.integers(0, n, size=(n_samples, n))

    samples = x[indices]

    return samples.mean(axis=1)