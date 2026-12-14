import numpy as np


def _validate_routing_inputs(X, router, k):
    x_arr = np.asarray(X, dtype=float)
    r_arr = np.asarray(router, dtype=float)

    if x_arr.ndim != 2:
        raise ValueError(f"X must be a 2-D array of shape (N, d), got ndim={x_arr.ndim}")
    if r_arr.ndim != 2:
        raise ValueError(f"router must be a 2-D array of shape (E, d), got ndim={r_arr.ndim}")

    n_tokens, d_x = x_arr.shape
    n_experts, d_r = r_arr.shape

    if d_x != d_r:
        raise ValueError(f"Feature dimension mismatch: X has d={d_x}, router has d={d_r}")

    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1 or k > n_experts:
        raise ValueError(f"k must be an integer between 1 and E={n_experts}, got {k}")

    return x_arr, r_arr, n_tokens, n_experts, int(k)


def _top_k_indices(scores_2d, k):
    """For each row of shape (M,), return ascending list of k winning column indices (ties -> lower index)."""
    # Stable sort on -scores breaks ties in favor of smaller column index.
    order = np.argsort(-scores_2d, axis=1, kind="mergesort")
    top_k = np.sort(order[:, :k], axis=1)
    return top_k


def expert_usage(X, router, k):
    """Return a list of E ints: how many tokens select each expert under top-k routing."""
    x_arr, r_arr, _, n_experts, k_val = _validate_routing_inputs(X, router, k)
    scores = x_arr @ r_arr.T
    selected = _top_k_indices(scores, k_val)
    counts = np.bincount(selected.ravel(), minlength=n_experts)
    return [int(c) for c in counts]


def prune_by_usage(X, router, experts, k, keep):
    """Return {"kept", "old_to_new", "router", "experts"} for the keep most used experts."""
    x_arr, r_arr, _, n_experts, k_val = _validate_routing_inputs(X, router, k)

    if isinstance(keep, bool) or not isinstance(keep, (int, np.integer)):
        raise ValueError(f"keep must be an integer, got {keep}")
    keep_val = int(keep)

    if len(experts) != n_experts:
        raise ValueError(f"Expected experts to have length E={n_experts}, got {len(experts)}")
    if not (1 <= k_val <= keep_val <= n_experts):
        raise ValueError(
            f"Require 1 <= k <= keep <= E, got k={k_val}, keep={keep_val}, E={n_experts}"
        )

    usage = expert_usage(x_arr, r_arr, k_val)
    # Sort by (-usage, old_index) so highest usage wins and ties keep smaller old index.
    ranked_indices = sorted(range(n_experts), key=lambda idx: (-usage[idx], idx))
    kept_sorted = sorted(ranked_indices[:keep_val])
    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(kept_sorted)}
    pruned_router = np.array(r_arr[kept_sorted], dtype=float, copy=True)
    pruned_experts = [experts[old_idx] for old_idx in kept_sorted]

    return {
        "kept": kept_sorted,
        "old_to_new": old_to_new,
        "router": pruned_router,
        "experts": pruned_experts,
    }


def pruning_report(X, router, k, kept):
    """Return {"routes_after", "unchanged_share", "kept_selection_share"} for the kept experts."""
    x_arr, r_arr, n_tokens, n_experts, k_val = _validate_routing_inputs(X, router, k)

    kept_list = [int(idx) for idx in kept]
    if len(kept_list) < k_val:
        raise ValueError(f"kept must have at least k={k_val} entries, got {len(kept_list)}")
    if len(set(kept_list)) != len(kept_list):
        raise ValueError("kept must not contain duplicate expert indices")
    if any(isinstance(idx, bool) or idx < 0 or idx >= n_experts for idx in kept_list):
        raise ValueError(f"All entries in kept must be valid expert indices in [0, {n_experts - 1}]")

    kept_sorted = sorted(kept_list)
    kept_set = set(kept_sorted)

    before_scores = x_arr @ r_arr.T
    before_selected = _top_k_indices(before_scores, k_val)

    kept_selections = int(sum(1 for idx in before_selected.ravel() if int(idx) in kept_set))
    total_selections = n_tokens * k_val
    kept_selection_share = 0.0 if total_selections == 0 else kept_selections / total_selections

    pruned_router = r_arr[kept_sorted]
    after_scores = x_arr @ pruned_router.T
    after_new_selected = _top_k_indices(after_scores, k_val)

    routes_after = []
    unchanged_tokens = 0
    for t in range(n_tokens):
        mapped_old = sorted(kept_sorted[int(new_idx)] for new_idx in after_new_selected[t])
        routes_after.append(mapped_old)
        before_old = [int(old_idx) for old_idx in before_selected[t]]
        if mapped_old == before_old:
            unchanged_tokens += 1

    unchanged_share = 0.0 if n_tokens == 0 else unchanged_tokens / n_tokens

    return {
        "routes_after": routes_after,
        "unchanged_share": round(float(unchanged_share), 4),
        "kept_selection_share": round(float(kept_selection_share), 4),
    }