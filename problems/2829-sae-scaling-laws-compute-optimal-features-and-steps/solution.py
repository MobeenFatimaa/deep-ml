import numpy as np


def frontier(runs, budgets):
    """Return [(budget, F, S, loss)] for the best run that fits each budget."""
    run_list = list(runs)
    result = []

    for budget in budgets:
        best_run = None
        best_key = None

        for f, s, loss in run_list:
            c = f * s
            if c <= budget:
                key = (loss, c, f)
                if best_key is None or key < best_key:
                    best_key = key
                    best_run = (f, s, loss)

        if best_run is not None:
            f, s, loss = best_run
            result.append((budget, f, s, loss))

    return result


def fit_power_law(x, y):
    """Return (a, k) of the least-squares fit of y = a * x**k in log space."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("x and y must be one-dimensional arrays of equal length.")
    if np.unique(x_arr).size < 2:
        raise ValueError("x must have at least two distinct values to fit a power law.")

    slope, intercept = np.polyfit(np.log(x_arr), np.log(y_arr), 1)
    a = float(np.exp(intercept))
    k = float(slope)
    return (a, k)


def allocation_exponents(front):
    """Return the power-law exponents of loss, F and S against compute along a frontier."""
    seen_pairs = set()
    computes = []
    losses = []
    features = []
    steps = []

    for _, f, s, loss in front:
        pair = (f, s)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            computes.append(f * s)
            losses.append(loss)
            features.append(f)
            steps.append(s)

    _, k_loss = fit_power_law(computes, losses)
    _, k_features = fit_power_law(computes, features)
    _, k_steps = fit_power_law(computes, steps)

    return {
        "loss": k_loss,
        "features": k_features,
        "steps": k_steps,
    }


def extrapolate(x, y, x_new):
    """Return the fitted power law's value at x_new."""
    a, k = fit_power_law(x, y)
    return float(a * (x_new ** k))