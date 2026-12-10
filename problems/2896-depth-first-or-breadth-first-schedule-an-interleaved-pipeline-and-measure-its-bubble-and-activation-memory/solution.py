import heapq


def peak_held(ops: list[tuple[str, int, int, int, int]]) -> int:
    """Largest number of (chunk, micro-batch) activations one GPU holds at the same tick."""
    if not ops:
        return 0

    f_start: dict[tuple[int, int], int] = {}
    b_end: dict[tuple[int, int], int] = {}

    for kind, c, j, start, end in ops:
        key = (c, j)
        if kind == "F":
            f_start[key] = start
        elif kind == "B":
            b_end[key] = end

    # Sweep-line events: (tick, delta).
    # Release (-1) at tick t happens before acquire (+1) at tick t, so sorting by
    # (tick, delta) naturally processes -1 before +1 when ticks are equal.
    events: list[tuple[int, int]] = []
    for key, s in f_start.items():
        events.append((s, 1))
        if key in b_end:
            events.append((b_end[key], -1))

    events.sort()
    current = 0
    peak = 0
    for _, delta in events:
        current += delta
        if current > peak:
            peak = current

    return peak


def schedule_pipeline(
    num_gpus: int,
    chunks_per_gpu: int,
    num_microbatches: int,
    fwd: int,
    bwd: int,
    priority: str,
) -> dict:
    """Greedy interleaved pipeline schedule. Returns step_time, bubble_ratio, peak_held, timeline."""
    int_params = (num_gpus, chunks_per_gpu, num_microbatches, fwd, bwd)
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in int_params):
        raise ValueError("num_gpus, chunks_per_gpu, num_microbatches, fwd, and bwd must be integers >= 1.")
    if priority not in ("depth", "breadth"):
        raise ValueError("priority must be 'depth' or 'breadth'.")

    p = num_gpus
    v = chunks_per_gpu
    m = num_microbatches
    n = p * v
    total_ops = 2 * n * m

    # Track completion tick of each operation: ("F", c, j) or ("B", c, j)
    end_tick: dict[tuple[str, int, int], int] = {}
    started: set[tuple[str, int, int]] = set()

    # Track per-GPU availability and recorded operations
    gpu_free_at = [0] * p
    timeline: list[list[tuple[str, int, int, int, int]]] = [[] for _ in range(p)]

    # Event min-heap of distinct end ticks (plus initial tick 0)
    event_ticks = [0]
    seen_ticks = {0}

    def is_ready(kind: str, c: int, j: int, t: int) -> bool:
        if (kind, c, j) in started:
            return False
        if kind == "F":
            if c == 0:
                return True
            prev = ("F", c - 1, j)
            return prev in end_tick and end_tick[prev] <= t
        else:
            if c == n - 1:
                prev = ("F", n - 1, j)
            else:
                prev = ("B", c + 1, j)
            return prev in end_tick and end_tick[prev] <= t

    def sort_key(op: tuple[str, int, int]) -> tuple[int, int, int]:
        kind, c, j = op
        # Backward always precedes forward (0 < 1)
        kind_rank = 0 if kind == "B" else 1
        if priority == "depth":
            # Highest chunk for F (-c), lowest chunk for B (+c)
            chunk_rank = c if kind == "B" else -c
        else:
            # Lowest chunk for F (+c), highest chunk for B (-c)
            chunk_rank = -c if kind == "B" else c
        return (kind_rank, chunk_rank, j)

    while len(started) < total_ops:
        t = heapq.heappop(event_ticks)

        for g in range(p):
            if gpu_free_at[g] > t:
                continue

            ready_ops: list[tuple[str, int, int]] = []
            for chunk_idx in range(v):
                c = chunk_idx * p + g
                for j in range(m):
                    if is_ready("B", c, j, t):
                        ready_ops.append(("B", c, j))
                    if is_ready("F", c, j, t):
                        ready_ops.append(("F", c, j))

            if not ready_ops:
                continue

            chosen_kind, chosen_c, chosen_j = min(ready_ops, key=sort_key)
            duration = fwd if chosen_kind == "F" else bwd
            op_end = t + duration

            started.add((chosen_kind, chosen_c, chosen_j))
            end_tick[(chosen_kind, chosen_c, chosen_j)] = op_end
            gpu_free_at[g] = op_end
            timeline[g].append((chosen_kind, chosen_c, chosen_j, t, op_end))

            if op_end not in seen_ticks:
                seen_ticks.add(op_end)
                heapq.heappush(event_ticks, op_end)

    step_time = max(gpu_free_at)
    busy_per_gpu = m * v * (fwd + bwd)
    total_busy = p * busy_per_gpu
    total_idle = p * step_time - total_busy
    bubble_ratio = round(total_idle / total_busy, 4)

    return {
        "step_time": step_time,
        "bubble_ratio": bubble_ratio,
        "peak_held": [peak_held(gpu_ops) for gpu_ops in timeline],
        "timeline": timeline,
    }