import numpy as np


def fit_linear_model(transitions, n_actions, n_features, ridge=0.0):
    """Per-action ridge least squares; returns (F, b) with F[a] @ phi ~ next features and b[a] @ phi ~ reward."""
    if ridge < 0:
        raise ValueError(f"ridge must be non-negative, got {ridge}")

    buckets = [[] for _ in range(n_actions)]
    for phi, a, r, phi_next in transitions:
        if isinstance(a, bool) or not isinstance(a, (int, np.integer)) or not (0 <= a < n_actions):
            raise ValueError(f"Action {a!r} out of range for n_actions={n_actions}")

        phi_arr = np.asarray(phi, dtype=float)
        phi_next_arr = np.asarray(phi_next, dtype=float)
        if phi_arr.ndim != 1 or phi_arr.shape[0] != n_features:
            raise ValueError(f"phi must have length {n_features}, got shape {phi_arr.shape}")
        if phi_next_arr.ndim != 1 or phi_next_arr.shape[0] != n_features:
            raise ValueError(f"phi_next must have length {n_features}, got shape {phi_next_arr.shape}")

        buckets[a].append((phi_arr, float(r), phi_next_arr))

    F = np.zeros((n_actions, n_features, n_features), dtype=float)
    b = np.zeros((n_actions, n_features), dtype=float)
    eye = np.eye(n_features, dtype=float)

    for a in range(n_actions):
        items = buckets[a]
        if not items:
            continue

        X = np.vstack([it[0] for it in items])
        r = np.array([it[1] for it in items], dtype=float)
        Y = np.vstack([it[2] for it in items])

        G = np.linalg.pinv(X.T @ X + ridge * eye)
        GX_T = G @ X.T
        F[a] = (GX_T @ Y).T
        b[a] = GX_T @ r

    return F, b


def _clean_round_list(arr, decimals=4):
    rounded = np.round(np.asarray(arr, dtype=float), decimals=decimals) + 0.0
    return [float(x) for x in rounded]


def predict(F, b, phi, actions):
    """Roll the model through a list of actions; returns (final features, predicted rewards), rounded to 4 decimals."""
    F_arr = np.asarray(F, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    x = np.asarray(phi, dtype=float).copy()

    rewards = []
    for a in actions:
        rewards.append(float(b_arr[a] @ x))
        x = F_arr[a] @ x

    return _clean_round_list(x, 4), _clean_round_list(rewards, 4)


def model_errors(F, b, transitions):
    """(feature_mse, reward_mse): per-action mean squared errors of the model on the transitions, rounded to 4 decimals."""
    F_arr = np.asarray(F, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    n_actions = F_arr.shape[0]

    feat_sums = np.zeros(n_actions, dtype=float)
    rew_sums = np.zeros(n_actions, dtype=float)
    counts = np.zeros(n_actions, dtype=int)

    for phi, a, r, phi_next in transitions:
        phi_arr = np.asarray(phi, dtype=float)
        phi_next_arr = np.asarray(phi_next, dtype=float)

        pred_next = F_arr[a] @ phi_arr
        pred_r = float(b_arr[a] @ phi_arr)

        diff_next = pred_next - phi_next_arr
        feat_sums[a] += float(np.dot(diff_next, diff_next))
        rew_sums[a] += (pred_r - float(r)) ** 2
        counts[a] += 1

    feature_mse = [
        float(np.round(feat_sums[a] / counts[a], 4) + 0.0) if counts[a] > 0 else 0.0
        for a in range(n_actions)
    ]
    reward_mse = [
        float(np.round(rew_sums[a] / counts[a], 4) + 0.0) if counts[a] > 0 else 0.0
        for a in range(n_actions)
    ]
    return feature_mse, reward_mse