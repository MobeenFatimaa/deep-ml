def _validate_params(M: int, N: int, K: int, T: int, c: int) -> None:
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in (M, N, K, T, c)):
        raise ValueError("M, N, K, T, and c must all be integers >= 1.")
    if M % T != 0 or K % T != 0 or N % (c * T) != 0:
        raise ValueError("T must divide M and K, and c * T must divide N.")


def coarsening_counts(M: int, N: int, K: int, T: int, c: int) -> dict:
    """Closed-form counts for the coarsened tiled kernel."""
    _validate_params(M, N, K, T, c)

    blocks_y = M // T
    blocks_x = N // (c * T)
    blocks = blocks_y * blocks_x
    threads_per_block = T * T
    threads = blocks * threads_per_block

    phases = K // T
    syncs_per_block = 2 * phases

    # Each phase loads T*T elements of A and c*T*T elements of B per block.
    loads_per_phase = (1 + c) * T * T
    global_loads_per_block = phases * loads_per_phase

    # Each k in 0..T-1 reads tile_A[ty][k] once and tile_B[i][k][tx] c times per thread.
    reads_per_phase = T * threads_per_block * (1 + c)
    shared_reads_per_block = phases * reads_per_phase

    # One T*T tile of A plus c tiles of B (each T*T).
    shared_floats_per_block = (1 + c) * T * T

    outputs_per_block = threads_per_block * c
    global_loads_per_output = global_loads_per_block / outputs_per_block
    shared_reads_per_output = shared_reads_per_block / outputs_per_block

    # For c = 1, shared reads per output is 2 * K.
    baseline_reads_per_output = 2.0 * K
    shared_read_reduction = baseline_reads_per_output / shared_reads_per_output

    return {
        "blocks": blocks,
        "threads_per_block": threads_per_block,
        "threads": threads,
        "syncs_per_block": syncs_per_block,
        "global_loads_per_block": global_loads_per_block,
        "shared_reads_per_block": shared_reads_per_block,
        "shared_floats_per_block": shared_floats_per_block,
        "global_loads_per_output": round(global_loads_per_output, 4),
        "shared_reads_per_output": round(shared_reads_per_output, 4),
        "shared_read_reduction": round(shared_read_reduction, 4),
    }


def emulate_tiled_matmul(A: list[list[float]], B: list[list[float]], T: int, c: int) -> dict:
    """Run the kernel's loop nest on the CPU, counting loads, reads, writes and barriers; also return C."""
    if not isinstance(A, list) or not A or not all(isinstance(row, list) and row for row in A):
        raise ValueError("A must be a non-empty list of non-empty lists.")
    if not isinstance(B, list) or not B or not all(isinstance(row, list) and row for row in B):
        raise ValueError("B must be a non-empty list of non-empty lists.")

    M = len(A)
    K = len(A[0])
    if any(len(row) != K for row in A):
        raise ValueError("All rows of A must have the same inner dimension.")

    if len(B) != K:
        raise ValueError("Row count of B must match column count of A.")
    N = len(B[0])
    if any(len(row) != N for row in B):
        raise ValueError("All rows of B must have the same inner dimension.")

    _validate_params(M, N, K, T, c)

    C = [[0.0 for _ in range(N)] for _ in range(M)]
    blocks = 0
    threads = 0
    global_loads = 0
    shared_writes = 0
    shared_reads = 0
    syncs = 0

    for by in range(M // T):
        for bx in range(N // (c * T)):
            blocks += 1
            threads += T * T
            acc = [[[0.0 for _ in range(c)] for _ in range(T)] for _ in range(T)]

            for q in range(K // T):
                tile_A = [[0.0 for _ in range(T)] for _ in range(T)]
                tile_B = [[[0.0 for _ in range(T)] for _ in range(T)] for _ in range(c)]

                # 1. Load A and B tiles from global memory into shared memory.
                for ty in range(T):
                    for tx in range(T):
                        a_val = float(A[by * T + ty][q * T + tx])
                        global_loads += 1
                        tile_A[ty][tx] = a_val
                        shared_writes += 1

                        for i in range(c):
                            b_val = float(B[q * T + ty][bx * c * T + i * T + tx])
                            global_loads += 1
                            tile_B[i][ty][tx] = b_val
                            shared_writes += 1

                # 2. First block barrier.
                syncs += 1

                # 3. Compute partial products across T steps of k.
                for ty in range(T):
                    for tx in range(T):
                        for k in range(T):
                            a_elem = tile_A[ty][k]
                            shared_reads += 1
                            for i in range(c):
                                b_elem = tile_B[i][k][tx]
                                shared_reads += 1
                                acc[ty][tx][i] += a_elem * b_elem

                # 4. Second block barrier.
                syncs += 1

            # Store accumulators into C (not counted).
            for ty in range(T):
                for tx in range(T):
                    row = by * T + ty
                    for i in range(c):
                        col = bx * c * T + i * T + tx
                        C[row][col] = acc[ty][tx][i]

    C_rounded = [[round(val, 4) for val in row] for row in C]

    return {
        "blocks": blocks,
        "threads": threads,
        "global_loads": global_loads,
        "shared_writes": shared_writes,
        "shared_reads": shared_reads,
        "syncs": syncs,
        "C": C_rounded,
    }