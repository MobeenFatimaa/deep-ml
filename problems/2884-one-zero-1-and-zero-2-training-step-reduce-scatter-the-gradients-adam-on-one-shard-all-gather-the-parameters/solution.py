import numpy as np


def _shard_bounds(n, P, rank):
    start = (rank * n) // P
    end = ((rank + 1) * n) // P
    return start, end


def reduce_scatter_mean(local_grads):
    """List of P arrays: entry i is shard i of the element-wise mean of the ranks' gradients."""
    if not local_grads:
        raise ValueError("local_grads must be non-empty")

    P = len(local_grads)
    grads = [np.asarray(g, dtype=float) for g in local_grads]
    n = grads[0].size
    if any(g.ndim != 1 or g.size != n for g in grads):
        raise ValueError("all rank gradients must be 1-D arrays of the same length")

    mean_grad = np.mean(np.stack(grads, axis=0), axis=0)
    shards = []
    for i in range(P):
        start, end = _shard_bounds(n, P, i)
        shards.append(mean_grad[start:end].copy())
    return shards


def adam_update(p, g, m, v, t, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
    """One Adam update with bias correction. Returns (p_new, m_new, v_new)."""
    if t < 1:
        raise ValueError("t must be >= 1")

    p_arr = np.asarray(p, dtype=float)
    g_arr = np.asarray(g, dtype=float)
    m_arr = np.asarray(m, dtype=float)
    v_arr = np.asarray(v, dtype=float)

    if not (p_arr.shape == g_arr.shape == m_arr.shape == v_arr.shape):
        raise ValueError("p, g, m, and v must have the same shape")

    m_new = beta1 * m_arr + (1.0 - beta1) * g_arr
    v_new = beta2 * v_arr + (1.0 - beta2) * (g_arr * g_arr)

    m_hat = m_new / (1.0 - (beta1 ** t))
    v_hat = v_new / (1.0 - (beta2 ** t))

    p_new = p_arr - lr * m_hat / (np.sqrt(v_hat) + eps)
    return p_new, m_new, v_new


def training_step(params, local_grads, m, v, t, stage, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
    """One step under 'dp', 'zero1' or 'zero2'. Returns a dict with params, m, v, collectives and stored."""
    if stage not in ("dp", "zero1", "zero2"):
        raise ValueError("stage must be 'dp', 'zero1', or 'zero2'")
    if t < 1:
        raise ValueError("t must be >= 1")
    if not local_grads:
        raise ValueError("local_grads must be non-empty")

    P = len(local_grads)
    p_full = np.asarray(params, dtype=float)
    n = p_full.size

    grads = [np.asarray(g, dtype=float) for g in local_grads]
    if any(g.ndim != 1 or g.size != n for g in grads):
        raise ValueError("every gradient must have length n")

    if len(m) != P or len(v) != P:
        raise ValueError("m and v must each have one entry per rank")

    m_arrays = [np.asarray(mi, dtype=float) for mi in m]
    v_arrays = [np.asarray(vi, dtype=float) for vi in v]

    for i in range(P):
        start, end = _shard_bounds(n, P, i)
        expected_len = n if stage == "dp" else (end - start)
        if m_arrays[i].ndim != 1 or m_arrays[i].size != expected_len:
            raise ValueError(f"m[{i}] has wrong length for stage '{stage}'")
        if v_arrays[i].ndim != 1 or v_arrays[i].size != expected_len:
            raise ValueError(f"v[{i}] has wrong length for stage '{stage}'")

    if stage == "dp":
        mean_grad = np.mean(np.stack(grads, axis=0), axis=0)
        out_params = []
        out_m = []
        out_v = []
        stored = []
        for i in range(P):
            p_new, m_new, v_new = adam_update(
                p_full, mean_grad, m_arrays[i], v_arrays[i], t, lr=lr, beta1=beta1, beta2=beta2, eps=eps
            )
            out_params.append([round(float(x), 8) for x in p_new])
            out_m.append([round(float(x), 8) for x in m_new])
            out_v.append([round(float(x), 8) for x in v_new])
            stored.append({"params": n, "grads": n, "opt_state": 2 * n})
        collectives = [("all_reduce", "gradients")]
    else:
        grad_shards = reduce_scatter_mean(grads)
        updated_shards = []
        out_m = []
        out_v = []
        stored = []

        for i in range(P):
            start, end = _shard_bounds(n, P, i)
            p_shard = p_full[start:end]
            p_new, m_new, v_new = adam_update(
                p_shard, grad_shards[i], m_arrays[i], v_arrays[i], t, lr=lr, beta1=beta1, beta2=beta2, eps=eps
            )
            updated_shards.append(p_new)
            out_m.append([round(float(x), 8) for x in m_new])
            out_v.append([round(float(x), 8) for x in v_new])

            shard_len = end - start
            grad_stored = shard_len if stage == "zero2" else n
            stored.append({
                "params": n,
                "grads": grad_stored,
                "opt_state": 2 * shard_len,
            })

        # All-gather updated shards in rank order.
        full_new = np.concatenate(updated_shards) if updated_shards else np.empty(0, dtype=float)
        full_rounded = [round(float(x), 8) for x in full_new]
        out_params = [list(full_rounded) for _ in range(P)]
        collectives = [("reduce_scatter", "gradients"), ("all_gather", "parameters")]

    return {
        "params": out_params,
        "m": out_m,
        "v": out_v,
        "collectives": collectives,
        "stored": stored,
    }