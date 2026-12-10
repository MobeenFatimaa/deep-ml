import numpy as np


def online_update(m, l, acc, scores, values):
    """Merge one tile of scores into the running max m, running sum l and running output acc."""
    m_arr = np.asarray(m, dtype=float)
    l_arr = np.asarray(l, dtype=float)
    acc_arr = np.asarray(acc, dtype=float)
    scores_arr = np.asarray(scores, dtype=float)
    values_arr = np.asarray(values, dtype=float)

    if m_arr.ndim != 1:
        raise ValueError("m must have shape (q,).")
    q = m_arr.shape[0]
    if l_arr.shape != (q,):
        raise ValueError("l must have shape (q,).")
    if acc_arr.ndim != 2 or acc_arr.shape[0] != q:
        raise ValueError("acc must have shape (q, d_v).")
    dv = acc_arr.shape[1]
    if scores_arr.shape[0] != q:
        raise ValueError("scores must have q rows.")
    k = scores_arr.shape[1]
    if values_arr.shape != (k, dv):
        raise ValueError("values must have shape (k, d_v).")

    tile_max = np.max(scores_arr, axis=1)
    m_next = np.maximum(m_arr, tile_max)

    # Use 0.0 as reference when m_next is -inf so -inf - 0.0 = -inf and exp(-inf) = 0.0.
    ref_m = np.where(np.isneginf(m_next), 0.0, m_next)
    scale_prev = np.exp(m_arr - ref_m)
    weights = np.exp(scores_arr - ref_m[:, None])

    l_next = l_arr * scale_prev + np.sum(weights, axis=1)
    acc_next = acc_arr * scale_prev[:, None] + (weights @ values_arr)

    unseen = np.isneginf(m_next)
    if np.any(unseen):
        l_next = np.where(unseen, 0.0, l_next)
        acc_next = np.where(unseen[:, None], 0.0, acc_next)

    return m_next, l_next, acc_next


def causal_ring_attention(Q, K, V, P, scheme="sequential"):
    """Causal attention on a ring of P ranks. Returns {"output", "lse", "skipped", "masked", "full"}."""
    if isinstance(P, bool) or not isinstance(P, int) or P < 1:
        raise ValueError("P must be an integer >= 1.")
    if scheme not in ("sequential", "zigzag"):
        raise ValueError("scheme must be 'sequential' or 'zigzag'.")

    Q_arr = np.asarray(Q, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    V_arr = np.asarray(V, dtype=float)

    if Q_arr.ndim != 2 or K_arr.ndim != 2 or V_arr.ndim != 2:
        raise ValueError("Q, K, and V must all be 2D arrays.")
    n, d = Q_arr.shape
    if K_arr.shape != (n, d):
        raise ValueError("K must have the same shape (n, d) as Q.")
    if V_arr.shape[0] != n:
        raise ValueError("V must have n rows.")
    dv = V_arr.shape[1]

    if scheme == "sequential":
        if n % P != 0:
            raise ValueError("For 'sequential' scheme, P must divide n.")
        num_chunks = P
        chunk_size = n // P
        rank_chunks = [[r] for r in range(P)]
    else:
        if n % (2 * P) != 0:
            raise ValueError("For 'zigzag' scheme, 2*P must divide n.")
        num_chunks = 2 * P
        chunk_size = n // (2 * P)
        rank_chunks = [[r, 2 * P - 1 - r] for r in range(P)]

    chunk_ranges = [(c_idx * chunk_size, (c_idx + 1) * chunk_size) for c_idx in range(num_chunks)]
    scale = 1.0 / np.sqrt(float(d))

    # Per-rank, per-query-chunk online softmax state
    state_m = [
        [np.full(chunk_size, -np.inf, dtype=float) for _ in range(len(rank_chunks[r]))]
        for r in range(P)
    ]
    state_l = [
        [np.zeros(chunk_size, dtype=float) for _ in range(len(rank_chunks[r]))]
        for r in range(P)
    ]
    state_acc = [
        [np.zeros((chunk_size, dv), dtype=float) for _ in range(len(rank_chunks[r]))]
        for r in range(P)
    ]

    skipped = [0] * P
    masked = [0] * P
    full = [0] * P

    for s in range(P):
        for r in range(P):
            kv_owner = (r - s) % P
            kv_chunk_indices = rank_chunks[kv_owner]
            q_chunk_indices = rank_chunks[r]

            for q_slot, q_c in enumerate(q_chunk_indices):
                q_start, q_end = chunk_ranges[q_c]
                q0, q1 = q_start, q_end - 1
                Q_tile = Q_arr[q_start:q_end]

                for kv_c in kv_chunk_indices:
                    k_start, k_end = chunk_ranges[kv_c]
                    k0, k1 = k_start, k_end - 1

                    if k0 > q1:
                        skipped[r] += 1
                        continue

                    K_tile = K_arr[k_start:k_end]
                    V_tile = V_arr[k_start:k_end]
                    scores = (Q_tile @ K_tile.T) * scale

                    if k1 <= q0:
                        full[r] += 1
                    else:
                        masked[r] += 1
                        q_pos = np.arange(q_start, q_end)[:, None]
                        k_pos = np.arange(k_start, k_end)[None, :]
                        scores = np.where(k_pos > q_pos, -np.inf, scores)

                    m_next, l_next, acc_next = online_update(
                        state_m[r][q_slot],
                        state_l[r][q_slot],
                        state_acc[r][q_slot],
                        scores,
                        V_tile,
                    )
                    state_m[r][q_slot] = m_next
                    state_l[r][q_slot] = l_next
                    state_acc[r][q_slot] = acc_next

    output = np.zeros((n, dv), dtype=float)
    lse = np.zeros(n, dtype=float)

    for r in range(P):
        for q_slot, q_c in enumerate(rank_chunks[r]):
            q_start, q_end = chunk_ranges[q_c]
            m_final = state_m[r][q_slot]
            l_final = state_l[r][q_slot]
            acc_final = state_acc[r][q_slot]

            output[q_start:q_end] = acc_final / l_final[:, None]
            lse[q_start:q_end] = m_final + np.log(l_final)

    return {
        "output": output,
        "lse": lse,
        "skipped": skipped,
        "masked": masked,
        "full": full,
    }