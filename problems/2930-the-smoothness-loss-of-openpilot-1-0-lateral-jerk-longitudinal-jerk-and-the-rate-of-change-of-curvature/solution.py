import numpy as np


def rate_of_change(x, dt):
    """Return the T - 1 forward differences (x[t+1] - x[t]) / dt, rounded to 6 decimals."""
    dt_val = float(dt)
    if dt_val <= 0.0:
        raise ValueError("dt must be greater than 0.")

    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim != 1 or x_arr.shape[0] < 2:
        raise ValueError("x must be a 1-D sequence with at least 2 values.")

    diffs = (x_arr[1:] - x_arr[:-1]) / dt_val
    return [round(float(val), 6) for val in diffs]


def commanded_curvature(a_lat, v, v_min=1.0):
    """Return a_lat / max(v, v_min)^2 at every step, rounded to 6 decimals."""
    v_min_val = float(v_min)
    if v_min_val <= 0.0:
        raise ValueError("v_min must be greater than 0.")

    a_lat_arr = np.asarray(a_lat, dtype=float)
    v_arr = np.asarray(v, dtype=float)

    if a_lat_arr.ndim != 1 or v_arr.ndim != 1:
        raise ValueError("a_lat and v must be 1-D sequences.")
    if a_lat_arr.shape[0] != v_arr.shape[0]:
        raise ValueError("a_lat and v must have the same length.")
    if a_lat_arr.shape[0] == 0:
        raise ValueError("Sequences must not be empty.")
    if np.any(v_arr < 0.0):
        raise ValueError("Speeds in v must be non-negative.")

    denom = np.maximum(v_arr, v_min_val) ** 2
    kappa = a_lat_arr / denom
    return [round(float(val), 6) for val in kappa]


def smoothness_loss(a_lat, a_long, v, dt, v_min=1.0, weights=(0.15, 0.05, 20.0)):
    """Return the mean weighted squared jerks and curvature rate, and their total, as a dict."""
    dt_val = float(dt)
    v_min_val = float(v_min)
    if dt_val <= 0.0:
        raise ValueError("dt must be greater than 0.")
    if v_min_val <= 0.0:
        raise ValueError("v_min must be greater than 0.")
    if len(weights) != 3:
        raise ValueError("weights must contain 3 elements: (w_lat, w_long, w_kappa).")

    a_lat_arr = np.asarray(a_lat, dtype=float)
    a_long_arr = np.asarray(a_long, dtype=float)
    v_arr = np.asarray(v, dtype=float)

    if a_lat_arr.ndim != 1 or a_long_arr.ndim != 1 or v_arr.ndim != 1:
        raise ValueError("a_lat, a_long, and v must be 1-D sequences.")
    n = a_lat_arr.shape[0]
    if a_long_arr.shape[0] != n or v_arr.shape[0] != n:
        raise ValueError("a_lat, a_long, and v must have the same length.")
    if n < 2:
        raise ValueError("Sequences must have at least 2 values.")
    if np.any(v_arr < 0.0):
        raise ValueError("Speeds in v must be non-negative.")

    w_lat, w_long, w_kappa = (float(weights[0]), float(weights[1]), float(weights[2]))

    j_lat = (a_lat_arr[1:] - a_lat_arr[:-1]) / dt_val
    j_long = (a_long_arr[1:] - a_long_arr[:-1]) / dt_val

    kappa_unrounded = a_lat_arr / (np.maximum(v_arr, v_min_val) ** 2)
    kappa_dot = (kappa_unrounded[1:] - kappa_unrounded[:-1]) / dt_val

    lat_jerk_mean = float(np.mean(w_lat * (j_lat ** 2)))
    long_jerk_mean = float(np.mean(w_long * (j_long ** 2)))
    curv_rate_mean = float(np.mean(w_kappa * (kappa_dot ** 2)))
    total_unrounded = lat_jerk_mean + long_jerk_mean + curv_rate_mean

    return {
        "lat_jerk": round(lat_jerk_mean, 6),
        "long_jerk": round(long_jerk_mean, 6),
        "curvature_rate": round(curv_rate_mean, 6),
        "total": round(total_unrounded, 6),
    }