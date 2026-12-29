import numpy as np


def ml_model(P, n, seed):
    """Sample n next states per (state, action) pair and return the observed frequencies, shape (S, A, S)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    P_arr = np.asarray(P, dtype=float)
    S, A, S2 = P_arr.shape
    if S != S2:
        raise ValueError(f"P must have shape (S, A, S), got {P_arr.shape}")

    rng = np.random.default_rng(seed)
    model = np.zeros((S, A, S), dtype=float)

    for s in range(S):
        for a in range(A):
            cdf = np.cumsum(P_arr[s, a])
            u = rng.random(n)
            idx = np.searchsorted(cdf, u, side="right")
            idx = np.minimum(idx, S - 1)
            counts = np.bincount(idx, minlength=S)
            model[s, a] = counts / float(n)

    return model


def solve_mdp(P, R, gamma, tol=1e-10):
    """Value iteration; returns (V, policy) with the greedy policy as a list of ints (lowest index on ties)."""
    if not (0.0 <= gamma < 1.0):
        raise ValueError(f"gamma must satisfy 0 <= gamma < 1, got {gamma}")

    P_arr = np.asarray(P, dtype=float)
    R_arr = np.asarray(R, dtype=float)

    V = np.zeros(P_arr.shape[0], dtype=float)
    while True:
        q = R_arr + gamma * (P_arr @ V)
        V_next = np.max(q, axis=1)
        delta = float(np.max(np.abs(V_next - V)))
        V = V_next
        if delta < tol:
            break

    q_final = R_arr + gamma * (P_arr @ V)
    policy = [int(a) for a in np.argmax(q_final, axis=1)]
    return V, policy


def price_of_model(P, R, gamma, start, n_list, seed):
    """For each n: (predicted, true, optimal) value of the start state, rounded to 4 decimals."""
    P_arr = np.asarray(P, dtype=float)
    R_arr = np.asarray(R, dtype=float)
    S, A, _ = P_arr.shape

    V_opt, _ = solve_mdp(P_arr, R_arr, gamma)
    opt_val = float(V_opt[start])

    eye = np.eye(S, dtype=float)
    results = []

    for n in n_list:
        P_hat = ml_model(P_arr, n, seed)
        V_hat, pi_hat = solve_mdp(P_hat, R_arr, gamma)

        P_pi = np.array([P_arr[s, pi_hat[s]] for s in range(S)], dtype=float)
        R_pi = np.array([R_arr[s, pi_hat[s]] for s in range(S)], dtype=float)
        V_pi = np.linalg.solve(eye - gamma * P_pi, R_pi)

        pred_r = float(np.round(V_hat[start], 4) + 0.0)
        true_r = float(np.round(V_pi[start], 4) + 0.0)
        opt_r = float(np.round(opt_val, 4) + 0.0)
        results.append((pred_r, true_r, opt_r))

    return results