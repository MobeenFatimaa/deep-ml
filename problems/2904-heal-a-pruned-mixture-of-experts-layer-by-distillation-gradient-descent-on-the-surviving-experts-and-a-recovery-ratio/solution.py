import numpy as np


def _validate_moe_inputs(X, router, experts, k):
    x_arr = np.asarray(X, dtype=float)
    r_arr = np.asarray(router, dtype=float)

    if x_arr.ndim != 2:
        raise ValueError(f"X must have shape (N, d), got ndim={x_arr.ndim}")
    if r_arr.ndim != 2:
        raise ValueError(f"router must have shape (E, d), got ndim={r_arr.ndim}")

    n_tokens, d_x = x_arr.shape
    n_experts, d_r = r_arr.shape

    if d_x != d_r:
        raise ValueError(f"Feature dimension mismatch: X has d={d_x}, router has d={d_r}")
    if len(experts) != n_experts:
        raise ValueError(f"Expected {n_experts} experts, got {len(experts)}")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1 or k > n_experts:
        raise ValueError(f"k must be an integer in [1, {n_experts}], got {k}")

    expert_mats = []
    out_dim = None
    for idx, w in enumerate(experts):
        w_arr = np.asarray(w, dtype=float)
        if w_arr.ndim != 2 or w_arr.shape[1] != d_x:
            raise ValueError(f"Expert {idx} must have shape (m, {d_x}), got {w_arr.shape}")
        if out_dim is None:
            out_dim = w_arr.shape[0]
        elif w_arr.shape[0] != out_dim:
            raise ValueError(f"Expert {idx} output dim {w_arr.shape[0]} != {out_dim}")
        expert_mats.append(w_arr)

    m_dim = 0 if out_dim is None else out_dim
    return x_arr, r_arr, expert_mats, n_tokens, n_experts, d_x, m_dim, int(k)


def _forward_with_details(x_arr, r_arr, expert_mats, k_val):
    n_tokens, _, m_dim = x_arr.shape[0], r_arr.shape[0], (expert_mats[0].shape[0] if expert_mats else 0)
    scores = x_arr @ r_arr.T  # (N, E)
    # Stable sort on -scores breaks exact ties in favor of lower expert index.
    order = np.argsort(-scores, axis=1, kind="mergesort")
    top_k_idx = order[:, :k_val]  # (N, k)
    top_k_scores = np.take_along_axis(scores, top_k_idx, axis=1)

    max_s = np.max(top_k_scores, axis=1, keepdims=True)
    exp_s = np.exp(top_k_scores - max_s)
    gates = exp_s / np.sum(exp_s, axis=1, keepdims=True)  # (N, k)

    outputs = np.zeros((n_tokens, m_dim), dtype=float)
    for t in range(n_tokens):
        acc = np.zeros((m_dim,), dtype=float)
        for pos in range(k_val):
            e_idx = int(top_k_idx[t, pos])
            g_val = float(gates[t, pos])
            acc = acc + g_val * (expert_mats[e_idx] @ x_arr[t])
        outputs[t] = acc

    return outputs, top_k_idx, gates


def _validate_kept(kept, n_experts, k_val):
    kept_list = [int(idx) for idx in kept]
    if len(set(kept_list)) != len(kept_list):
        raise ValueError("kept must not contain duplicate indices")
    if any(isinstance(idx, bool) or idx < 0 or idx >= n_experts for idx in kept_list):
        raise ValueError(f"kept indices must be in [0, {n_experts - 1}]")
    if len(kept_list) < k_val:
        raise ValueError(f"k ({k_val}) cannot exceed number of surviving experts ({len(kept_list)})")
    return sorted(kept_list)


def moe_forward(X, router, experts, k):
    """Return the (N, m) outputs of a top-k mixture-of-experts layer with linear experts."""
    x_arr, r_arr, expert_mats, _, _, _, _, k_val = _validate_moe_inputs(X, router, experts, k)
    outputs, _, _ = _forward_with_details(x_arr, r_arr, expert_mats, k_val)
    return outputs


def heal_experts(X, router, experts, kept, k, lr, steps):
    """Return the surviving experts after `steps` gradient steps toward the unpruned layer's outputs."""
    x_arr, r_arr, expert_mats, n_tokens, n_experts, d_x, m_dim, k_val = _validate_moe_inputs(
        X, router, experts, k
    )
    kept_sorted = _validate_kept(kept, n_experts, k_val)
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, got {steps}")

    teacher_out, _, _ = _forward_with_details(x_arr, r_arr, expert_mats, k_val)

    sub_router = r_arr[kept_sorted]
    surviving_weights = [np.array(expert_mats[idx], dtype=float, copy=True) for idx in kept_sorted]

    # Freeze router, surviving top-k assignments, and gates during healing.
    _, sub_top_k, sub_gates = _forward_with_details(x_arr, sub_router, surviving_weights, k_val)

    lr_val = float(lr)
    num_steps = int(steps)

    for _ in range(num_steps):
        student_out = np.zeros((n_tokens, m_dim), dtype=float)
        for t in range(n_tokens):
            acc = np.zeros((m_dim,), dtype=float)
            for pos in range(k_val):
                s_idx = int(sub_top_k[t, pos])
                g_val = float(sub_gates[t, pos])
                acc = acc + g_val * (surviving_weights[s_idx] @ x_arr[t])
            student_out[t] = acc

        residuals = student_out - teacher_out  # (N, m)
        grads = [np.zeros((m_dim, d_x), dtype=float) for _ in range(len(kept_sorted))]

        for t in range(n_tokens):
            for pos in range(k_val):
                s_idx = int(sub_top_k[t, pos])
                g_val = float(sub_gates[t, pos])
                grads[s_idx] += (2.0 / n_tokens) * g_val * np.outer(residuals[t], x_arr[t])

        for s_idx in range(len(kept_sorted)):
            surviving_weights[s_idx] = surviving_weights[s_idx] - lr_val * grads[s_idx]

    return surviving_weights


def _mean_sq_dist(preds, targets):
    diff = preds - targets
    return float(np.mean(np.sum(diff * diff, axis=1)))


def _metric_dict(l_before, l_pruned, l_healed):
    denom = l_pruned - l_before
    if abs(denom) < 1e-12:
        recovery = 1.0
    else:
        recovery = (l_pruned - l_healed) / denom

    return {
        "before": round(float(l_before), 4),
        "pruned": round(float(l_pruned), 4),
        "healed": round(float(l_healed), 4),
        "recovery": round(float(recovery), 4),
    }


def healing_report(X, Y, router, experts, kept, k, lr, steps):
    """Return {"token_error_pruned", "distill", "task"} for pruning to `kept` and healing."""
    x_arr, r_arr, expert_mats, n_tokens, n_experts, _, m_dim, k_val = _validate_moe_inputs(
        X, router, experts, k
    )
    kept_sorted = _validate_kept(kept, n_experts, k_val)
    y_arr = np.asarray(Y, dtype=float)
    if y_arr.shape != (n_tokens, m_dim):
        raise ValueError(f"Y must have shape ({n_tokens}, {m_dim}), got {y_arr.shape}")

    teacher_out = moe_forward(x_arr, r_arr, expert_mats, k_val)
    pruned_router = r_arr[kept_sorted]
    pruned_experts_init = [expert_mats[idx] for idx in kept_sorted]
    pruned_out = moe_forward(x_arr, pruned_router, pruned_experts_init, k_val)

    healed_experts = heal_experts(x_arr, r_arr, expert_mats, kept_sorted, k_val, lr, steps)
    healed_out = moe_forward(x_arr, pruned_router, healed_experts, k_val)

    per_token_sq = np.sum((pruned_out - teacher_out) ** 2, axis=1)
    token_error_pruned = [round(float(val), 4) for val in per_token_sq]

    distill_before = _mean_sq_dist(teacher_out, teacher_out)
    distill_pruned = _mean_sq_dist(pruned_out, teacher_out)
    distill_healed = _mean_sq_dist(healed_out, teacher_out)

    task_before = _mean_sq_dist(teacher_out, y_arr)
    task_pruned = _mean_sq_dist(pruned_out, y_arr)
    task_healed = _mean_sq_dist(healed_out, y_arr)

    return {
        "token_error_pruned": token_error_pruned,
        "distill": _metric_dict(distill_before, distill_pruned, distill_healed),
        "task": _metric_dict(task_before, task_pruned, task_healed),
    }