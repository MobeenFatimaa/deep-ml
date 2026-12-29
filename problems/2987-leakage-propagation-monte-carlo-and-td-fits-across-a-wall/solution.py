import numpy as np

# ---- provided
def rbf_features(n_states, centers, sigma):
    """Gaussian bump features: Phi[s, j] = exp(-(s - centers[j])**2 / (2 * sigma**2)), shape (n_states, k)."""
    s = np.arange(n_states, dtype=float)[:, None]
    c = np.asarray(centers, dtype=float)[None, :]
    return np.exp(-(s - c) ** 2 / (2.0 * sigma ** 2))
# ---- end provided


def wall_chain(n_states, wall, goal, reward=1.0):
    """(P, r) of the random walk on a chain cut by a wall between states wall-1 and wall."""
    if not (1 <= wall <= n_states - 1):
        raise ValueError(f"wall must satisfy 1 <= wall <= n_states - 1, got {wall}")
    if not (0 <= goal <= n_states - 1):
        raise ValueError(f"goal must satisfy 0 <= goal <= n_states - 1, got {goal}")

    P = np.zeros((n_states, n_states), dtype=float)
    for s in range(n_states):
        left = s - 1
        if left < 0 or (s >= wall and left < wall):
            P[s, s] += 0.5
        else:
            P[s, left] += 0.5

        right = s + 1
        if right >= n_states or (s < wall and right >= wall):
            P[s, s] += 0.5
        else:
            P[s, right] += 0.5

    r = np.zeros(n_states, dtype=float)
    r[goal] = float(reward)
    return P, r


def fit_mc_td(P, r, gamma, Phi, d=None):
    """(v, v_mc, v_td): true values, weighted least-squares fit, and TD fixed-point fit."""
    P = np.asarray(P, dtype=float)
    r = np.asarray(r, dtype=float)
    Phi = np.asarray(Phi, dtype=float)

    n_states = P.shape[0]
    if Phi.ndim != 2 or Phi.shape[0] != n_states:
        raise ValueError(f"Phi must have shape (n_states, k), got {Phi.shape}")

    if d is None:
        d_vec = np.ones(n_states, dtype=float)
    else:
        d_vec = np.asarray(d, dtype=float)
        if d_vec.shape != (n_states,):
            raise ValueError(f"d must have length {n_states}, got {d_vec.shape}")

    I = np.eye(n_states, dtype=float)
    v = np.linalg.solve(I - gamma * P, r)

    Phi_T_D = Phi.T * d_vec[None, :]
    w_mc = np.linalg.solve(Phi_T_D @ Phi, Phi_T_D @ v)
    v_mc = Phi @ w_mc

    A_td = Phi_T_D @ (Phi - gamma * (P @ Phi))
    b_td = Phi_T_D @ r
    w_td = np.linalg.solve(A_td, b_td)
    v_td = Phi @ w_td

    return v, v_mc, v_td


def _clean_round_list(arr, decimals=4):
    rounded = np.round(np.asarray(arr, dtype=float), decimals=decimals) + 0.0
    return [float(x) for x in rounded]


def leakage_report(P, r, gamma, Phi, far_states, d=None):
    """Dict with v, per-state errors of both fits, and their mean absolute error over far_states."""
    v, v_mc, v_td = fit_mc_td(P, r, gamma, Phi, d=d)
    mc_err = v_mc - v
    td_err = v_td - v

    far_idx = list(far_states)
    mc_far = float(np.mean(np.abs(mc_err[far_idx]))) if len(far_idx) > 0 else 0.0
    td_far = float(np.mean(np.abs(td_err[far_idx]))) if len(far_idx) > 0 else 0.0

    return {
        "v": _clean_round_list(v, 4),
        "mc_err": _clean_round_list(mc_err, 4),
        "td_err": _clean_round_list(td_err, 4),
        "mc_far": float(np.round(mc_far, 4) + 0.0),
        "td_far": float(np.round(td_far, 4) + 0.0),
    }