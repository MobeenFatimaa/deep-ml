import numpy as np


def _normalize_columns(W, name="W_dec"):
    """Validate 2D shape and return column-normalized float array, raising on zero norm."""
    W_arr = np.asarray(W, dtype=float)
    if W_arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array of shape (D, F).")
    if W_arr.shape[0] == 0 or W_arr.shape[1] == 0:
        raise ValueError(f"{name} must have positive dimensions.")

    norms = np.linalg.norm(W_arr, axis=0)
    if np.any(norms == 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError(f"{name} contains one or more zero-norm or non-finite columns.")

    return W_arr / norms


def nearest_features(W_dec, i, k):
    """Return the k most cosine-similar features to feature i as [(index, cosine)]."""
    W_norm = _normalize_columns(W_dec, "W_dec")
    num_features = W_norm.shape[1]

    if i < 0 or i >= num_features:
        raise IndexError("Feature index i is out of range.")
    if k < 0:
        raise ValueError("k must be non-negative.")

    sims = W_norm[:, i] @ W_norm
    candidates = [
        (int(j), float(sims[j]))
        for j in range(num_features)
        if j != i
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    return candidates[: min(k, len(candidates))]


def split_map(W_small, W_large, tau):
    """Return ({small index: [children in the larger SAE]}, [new larger-SAE features])."""
    small_norm = _normalize_columns(W_small, "W_small")
    large_norm = _normalize_columns(W_large, "W_large")

    if small_norm.shape[0] != large_norm.shape[0]:
        raise ValueError("W_small and W_large must have the same feature dimension D.")

    num_small = small_norm.shape[1]
    num_large = large_norm.shape[1]

    # Shape: (F_small, F_large)
    sim_matrix = small_norm.T @ large_norm

    children = {s: [] for s in range(num_small)}
    new = []

    for l in range(num_large):
        best_s = 0
        best_sim = float(sim_matrix[0, l])
        for s in range(1, num_small):
            cur_sim = float(sim_matrix[s, l])
            if cur_sim > best_sim:
                best_sim = cur_sim
                best_s = s

        if best_sim >= tau:
            children[best_s].append(int(l))
        else:
            new.append(int(l))

    for s in range(num_small):
        children[s].sort()
    new.sort()

    return children, new