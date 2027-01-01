import numpy as np


def running_total(x):
    """Return the cumulative sum of x."""
    return np.cumsum(x)


def window_sums(x, width):
    """Return the sum of every block of width neighbouring entries."""
    if width < 1 or width > len(x):
        raise ValueError("Invalid window width")

    cumulative = np.concatenate(([0.0], np.cumsum(x)))

    return cumulative[width:] - cumulative[:-width]


def moving_average(x, width):
    """Return the mean of every block of width neighbouring entries."""
    return window_sums(x, width) / width