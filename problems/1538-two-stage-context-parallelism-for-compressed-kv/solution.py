import numpy as np


def compress_blocks(kv, seq_ids, m):
    """
    Compress a contiguous token array kv (n, c) per sequence: for each sequence id in order of
    first appearance, chunk its rows into blocks of m (drop the trailing remainder) and emit
    the mean of each block. Returns an array of shape (num_blocks, c).
    """
    if m <= 0:
        raise ValueError("m must be a positive integer.")

    arr = np.asarray(kv)
    if arr.ndim != 2:
        raise ValueError("kv must be a 2D array of shape (n, c).")

    n, c = arr.shape
    out_dtype = np.result_type(arr.dtype, np.float64)

    if n == 0 or len(seq_ids) == 0:
        return np.zeros((0, c), dtype=out_dtype)

    if len(seq_ids) != n:
        raise ValueError("seq_ids must have the same length as kv.")

    blocks = []
    start = 0
    while start < n:
        sid = seq_ids[start]
        end = start + 1
        while end < n and seq_ids[end] == sid:
            end += 1

        seq_len = end - start
        num_full_blocks = seq_len // m
        if num_full_blocks > 0:
            usable = arr[start : start + num_full_blocks * m]
            reshaped = usable.reshape(num_full_blocks, m, c)
            blocks.append(reshaped.mean(axis=1, dtype=out_dtype))

        start = end

    if not blocks:
        return np.zeros((0, c), dtype=out_dtype)

    return np.vstack(blocks).astype(out_dtype, copy=False)


def cp_two_stage(shards, seq_ids, m):
    """
    Emulate the two-stage CP communication of report section 3.4.3.
    shards: list of cp_size arrays (s, c) in rank order; seq_ids: labels for all cp_size*s tokens.
    Stage one: rank r receives the last m rows of rank r-1 and compresses the blocks whose last
    token is local, padding with zero rows to s//m + 1 rows.
    Stage two: all-gather, keep the valid rows in rank order, pad with zeros to cp_size*(s//m).
    Returns {"compressed": (cp_size*s//m, c) array, "valid": list of bools, "per_rank_counts": list}.
    """
    if m <= 0:
        raise ValueError("m must be a positive integer.")

    cp_size = len(shards)
    if cp_size == 0:
        return {
            "compressed": np.zeros((0, 0), dtype=np.float64),
            "valid": [],
            "per_rank_counts": [],
        }

    shard_arrays = [np.asarray(sh) for sh in shards]
    s, c = shard_arrays[0].shape

    total_tokens = cp_size * s
    if len(seq_ids) != total_tokens:
        raise ValueError("seq_ids must cover all cp_size * s tokens.")

    out_dtype = np.result_type(*(sh.dtype for sh in shard_arrays), np.float64)
    full_kv = np.concatenate(shard_arrays, axis=0).astype(out_dtype, copy=False)

    # Compute each token's offset within its contiguous sequence
    offsets = np.zeros(total_tokens, dtype=np.int64)
    run_start = 0
    while run_start < total_tokens:
        sid = seq_ids[run_start]
        run_end = run_start + 1
        while run_end < total_tokens and seq_ids[run_end] == sid:
            run_end += 1
        offsets[run_start:run_end] = np.arange(run_end - run_start, dtype=np.int64)
        run_start = run_end

    # A token at global index g ends a block iff (offsets[g] + 1) % m == 0
    block_end_indices = [
        g for g in range(total_tokens) if (offsets[g] + 1) % m == 0
    ]

    blocks_per_shard = s // m
    stage1_rows_per_rank = blocks_per_shard + 1
    rank_real_blocks = []
    per_rank_counts = []

    for r in range(cp_size):
        prev_tail = (
            shard_arrays[r - 1][-min(m, s) :].astype(out_dtype, copy=False)
            if r > 0 and s > 0
            else np.zeros((0, c), dtype=out_dtype)
        )
        local_shard = shard_arrays[r].astype(out_dtype, copy=False)
        window = np.concatenate([prev_tail, local_shard], axis=0)
        window_global_start = (r * s) - prev_tail.shape[0]

        rank_start = r * s
        rank_end = (r + 1) * s

        owned_means = []
        for g in block_end_indices:
            if rank_start <= g < rank_end:
                block_start = g - m + 1
                local_start = block_start - window_global_start
                local_end = g + 1 - window_global_start
                if local_start >= 0 and local_end <= window.shape[0]:
                    block_mean = window[local_start:local_end].mean(axis=0, dtype=out_dtype)
                else:
                    block_mean = full_kv[block_start : g + 1].mean(axis=0, dtype=out_dtype)
                owned_means.append(block_mean)

        count = len(owned_means)
        per_rank_counts.append(count)
        rank_real_blocks.append(owned_means)

        pad_count = stage1_rows_per_rank - count
        if pad_count > 0:
            _ = np.zeros((pad_count, c), dtype=out_dtype)

    total_slots = cp_size * blocks_per_shard
    real_rows = [row for rank_rows in rank_real_blocks for row in rank_rows]
    num_real = len(real_rows)

    compressed = np.zeros((total_slots, c), dtype=out_dtype)
    if num_real > 0:
        compressed[:num_real] = np.vstack(real_rows)

    valid = [i < num_real for i in range(total_slots)]

    return {
        "compressed": compressed,
        "valid": valid,
        "per_rank_counts": per_rank_counts,
    }