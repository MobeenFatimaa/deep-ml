import numpy as np


def moe_lb(rank_loads):
    """Slowest rank load over the mean rank load, rounded to 4 decimals."""
    arr = np.asarray(rank_loads, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    mean_load = float(np.mean(arr))
    if mean_load == 0.0:
        return 1.0
    return round(float(np.max(arr)) / mean_load, 4)


def eplb_assign(loads, n_ranks, redundant_per_rank):
    """Return {"replicas", "placement", "rank_loads", "moe_lb"} for the greedy replica allocation and placement."""
    w = [float(x) for x in loads]
    num_experts = len(w)
    slots_per_rank = (num_experts // n_ranks) + redundant_per_rank
    total_replica_slots = n_ranks * redundant_per_rank

    copies = [1] * num_experts

    for _ in range(total_replica_slots):
        best_idx = -1
        best_ratio = -1.0
        for idx in range(num_experts):
            if copies[idx] >= n_ranks:
                continue
            ratio = w[idx] / copies[idx]
            if ratio > best_ratio:
                best_ratio = ratio
                best_idx = idx
        if best_idx == -1:
            break
        copies[best_idx] += 1

    order = sorted(
        range(num_experts),
        key=lambda idx: (-(w[idx] / copies[idx]), idx),
    )

    rank_current_loads = [0.0] * n_ranks
    rank_experts: list[list[int]] = [[] for _ in range(n_ranks)]

    for idx in order:
        free_ranks = [r for r in range(n_ranks) if len(rank_experts[r]) < slots_per_rank]
        if not free_ranks:
            copies[idx] = 0
            continue

        placed_copies = min(copies[idx], len(free_ranks))
        copies[idx] = placed_copies

        free_ranks.sort(key=lambda r: (rank_current_loads[r], r))
        piece = w[idx] / placed_copies

        for r in free_ranks[:placed_copies]:
            rank_experts[r].append(idx)
            rank_current_loads[r] += piece

    for r in range(n_ranks):
        rank_experts[r].sort()

    lb = moe_lb(rank_current_loads)
    rounded_loads = [round(val, 4) for val in rank_current_loads]

    return {
        "replicas": copies,
        "placement": rank_experts,
        "rank_loads": rounded_loads,
        "moe_lb": lb,
    }