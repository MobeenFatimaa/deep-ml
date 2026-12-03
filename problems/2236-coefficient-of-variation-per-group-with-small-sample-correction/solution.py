import numpy as np

def grouped_cv(values, groups):
    """Return {group: bias-corrected coefficient of variation or None}."""

    result = {}

    for group in dict.fromkeys(groups):
        # Get values belonging to the current group
        group_values = np.array([
            v for v, g in zip(values, groups) if g == group
        ])

        n = len(group_values)

        # Sample standard deviation requires at least 2 values
        if n < 2:
            result[group] = None
            continue

        mean = np.mean(group_values)

        # CV is undefined when the mean is zero
        if mean == 0:
            result[group] = None
            continue

        # Calculate sample standard deviation
        std = np.std(group_values, ddof=1)

        # Apply small-sample bias correction
        cv = (1 + 1 / (4 * n)) * (std / abs(mean))

        result[group] = float(cv)

    return result