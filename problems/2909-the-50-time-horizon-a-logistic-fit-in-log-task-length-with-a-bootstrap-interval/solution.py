import numpy as np


def _sigmoid(z):
    z_arr = np.asarray(z, dtype=float)
    pos = z_arr >= 0
    out = np.empty_like(z_arr, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    exp_z = np.exp(z_arr[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def fit_logistic(times, successes, lam=0.1, steps=15):
    """Exactly `steps` Newton steps from a = b = 0 on the penalized negative log-likelihood; return (a, b)."""
    t = np.asarray(times, dtype=float)
    y = np.asarray(successes, dtype=float)

    if t.ndim != 1 or y.ndim != 1 or t.size == 0 or t.size != y.size:
        raise ValueError("times and successes must be non-empty 1-D sequences of equal length")
    if np.any(t <= 0.0):
        raise ValueError("all task times must be positive")
    if np.all(y == y[0]):
        raise ValueError("outcomes must not all be equal")

    x = np.log2(t)
    a = 0.0
    b = 0.0

    for _ in range(int(steps)):
        p = _sigmoid(a + b * x)
        w = p * (1.0 - p)
        diff = p - y

        g0 = float(np.sum(diff))
        g1 = float(np.sum(diff * x) + lam * b)
        g = np.array([g0, g1], dtype=float)

        h00 = float(np.sum(w))
        h01 = float(np.sum(w * x))
        h11 = float(np.sum(w * x * x) + lam)
        H = np.array([[h00, h01], [h01, h11]], dtype=float)

        delta = np.linalg.solve(H, g)
        a -= float(delta[0])
        b -= float(delta[1])

    return float(a), float(b)


def time_horizon(times, successes, lam=0.1, steps=15):
    """Task length in seconds at which the fitted success probability is 0.5."""
    a, b = fit_logistic(times, successes, lam=lam, steps=steps)
    if not (b < -1e-8):
        raise ValueError("fitted slope must be strictly negative (b < -1e-8)")
    return float(2.0 ** (-a / b))


def horizon_interval(times, successes, n_boot, seed, lam=0.1, steps=15):
    """Percentile bootstrap over tasks; return (low, high, kept)."""
    t = np.asarray(times, dtype=float)
    y = np.asarray(successes, dtype=float)

    if t.ndim != 1 or y.ndim != 1 or t.size == 0 or t.size != y.size:
        raise ValueError("times and successes must be non-empty 1-D sequences of equal length")

    n = t.size
    rng = np.random.default_rng(seed)
    horizons = []

    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        try:
            h = time_horizon(t[idx], y[idx], lam=lam, steps=steps)
        except ValueError:
            continue
        horizons.append(h)

    if not horizons:
        raise ValueError("no bootstrap resamples yielded a valid time horizon")

    low, high = np.percentile(np.asarray(horizons, dtype=float), [2.5, 97.5])
    return float(low), float(high), len(horizons)