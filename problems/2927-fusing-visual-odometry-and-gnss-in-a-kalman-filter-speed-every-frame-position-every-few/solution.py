import math
import numpy as np


def predict(x, P, accel, dt, q):
    """One prediction step of the [position, speed] filter with an accelerometer input. Return (x, P)."""
    x_arr = np.asarray(x, dtype=float).reshape(2).copy()
    P_arr = np.asarray(P, dtype=float).reshape(2, 2).copy()
    a = float(accel)
    dt_f = float(dt)
    q_f = float(q)

    F = np.array([[1.0, dt_f], [0.0, 1.0]], dtype=float)
    G = np.array([0.5 * dt_f * dt_f, dt_f], dtype=float)

    x_next = F @ x_arr + G * a
    P_next = F @ P_arr @ F.T + q_f * np.outer(G, G)
    return x_next, P_next


def update(x, P, z, h, r):
    """One update with a scalar measurement z = h x + noise of variance r. Return (x, P, K)."""
    x_arr = np.asarray(x, dtype=float).reshape(2).copy()
    P_arr = np.asarray(P, dtype=float).reshape(2, 2).copy()
    h_vec = np.asarray(h, dtype=float).reshape(2)
    z_f = float(z)
    r_f = float(r)

    innovation = z_f - float(h_vec @ x_arr)
    Ph = P_arr @ h_vec
    s = float(h_vec @ Ph) + r_f
    K = Ph / s

    x_next = x_arr + K * innovation
    P_next = P_arr - np.outer(K, h_vec) @ P_arr
    return x_next, P_next, K


def fuse_track(x0, P0, accel, vo, gnss, dt, q, r_vo, r_gnss):
    """Run the filter over all steps; vo and gnss entries may be None. Return positions, velocities, pos_std."""
    n = len(accel)
    if len(vo) != n or len(gnss) != n:
        raise ValueError("accel, vo, and gnss must have the same length.")
    if not (dt > 0 and q >= 0 and r_vo > 0 and r_gnss > 0):
        raise ValueError("Require dt > 0, q >= 0, r_vo > 0, and r_gnss > 0.")

    x = np.asarray(x0, dtype=float).reshape(2).copy()
    P = np.asarray(P0, dtype=float).reshape(2, 2).copy()

    h_vo = np.array([0.0, 1.0], dtype=float)
    h_gnss = np.array([1.0, 0.0], dtype=float)

    positions = []
    velocities = []
    pos_std = []

    for k in range(n):
        x, P = predict(x, P, accel[k], dt, q)
        if vo[k] is not None:
            x, P, _ = update(x, P, vo[k], h_vo, r_vo)
        if gnss[k] is not None:
            x, P, _ = update(x, P, gnss[k], h_gnss, r_gnss)

        positions.append(round(float(x[0]), 4))
        velocities.append(round(float(x[1]), 4))
        pos_std.append(round(math.sqrt(max(float(P[0, 0]), 0.0)), 4))

    return {
        "positions": positions,
        "velocities": velocities,
        "pos_std": pos_std,
    }