import numpy as np


def plan_times(n=33, horizon=10.0, power=2.0):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError(f"n must be an integer >= 2, got {n!r}.")
    horizon_f = float(horizon)
    power_f = float(power)
    if horizon_f <= 0.0:
        raise ValueError(f"horizon must be > 0, got {horizon!r}.")
    if power_f <= 0.0:
        raise ValueError(f"power must be > 0, got {power!r}.")

    i = np.arange(n, dtype=float)
    return horizon_f * ((i / (n - 1)) ** power_f)


def resample(t_src, x_src, t_query):
    t_s = np.asarray(t_src, dtype=float)
    x_s = np.asarray(x_src, dtype=float)
    t_q = np.asarray(t_query, dtype=float)

    if t_s.ndim != 1 or x_s.ndim != 1 or t_s.shape[0] != x_s.shape[0]:
        raise ValueError("t_src and x_src must be 1-D arrays of the same length.")
    if t_s.shape[0] < 2:
        raise ValueError("t_src and x_src must have at least 2 entries.")
    if np.any(np.diff(t_s) <= 0.0):
        raise ValueError("t_src must be strictly increasing.")

    if t_q.size > 0:
        if np.any(t_q < t_s[0]) or np.any(t_q > t_s[-1]):
            raise ValueError("t_query contains values outside [t_src[0], t_src[-1]].")

    return np.interp(t_q, t_s, x_s).astype(float, copy=False)


def window_error(plan_t, t_dense, x_dense, t0, t1):
    t_d = np.asarray(t_dense, dtype=float)
    x_d = np.asarray(x_dense, dtype=float)
    p_t = np.asarray(plan_t, dtype=float)

    mask = (t_d >= t0) & (t_d <= t1)
    if not np.any(mask):
        raise ValueError(f"No dense samples lie in window [{t0}, {t1}].")

    plan_x = resample(t_d, x_d, p_t)
    rebuilt_window = resample(p_t, plan_x, t_d[mask])
    max_err = float(np.max(np.abs(rebuilt_window - x_d[mask])))
    return round(max_err, 6)


def compare_grids(t_dense, x_dense, windows, n=33, horizon=10.0, power=2.0):
    fine_t = plan_times(n=n, horizon=horizon, power=power)
    uniform_t = plan_times(n=n, horizon=horizon, power=1.0)

    results = []
    for t0, t1 in windows:
        fine_points = int(np.sum((fine_t >= t0) & (fine_t <= t1)))
        fine_err = float(window_error(fine_t, t_dense, x_dense, t0, t1))

        uniform_points = int(np.sum((uniform_t >= t0) & (uniform_t <= t1)))
        uniform_err = float(window_error(uniform_t, t_dense, x_dense, t0, t1))

        results.append((fine_points, fine_err, uniform_points, uniform_err))

    return results