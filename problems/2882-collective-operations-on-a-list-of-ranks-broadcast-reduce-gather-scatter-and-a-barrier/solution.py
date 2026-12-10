VALID_OPS = ("sum", "mean", "max")


def _fmt_num(x) -> float:
    return round(float(x), 6)


def _fmt_list(seq) -> list[float]:
    return [_fmt_num(v) for v in seq]


def _validate_non_empty_ranks(seq, name: str = "buffers") -> int:
    if not isinstance(seq, list) or len(seq) == 0:
        raise ValueError(f"{name} must be a non-empty list.")
    return len(seq)


def _validate_rank_index(idx, p: int, name: str) -> int:
    if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= p:
        raise ValueError(f"{name} must be an integer in 0..{p - 1}.")
    return idx


def _validate_op(op: str) -> str:
    if op not in VALID_OPS:
        raise ValueError(f"Unknown op '{op}'; expected one of {VALID_OPS}.")
    return op


def _combine_equal_length(lists_of_nums: list[list], op: str) -> list[float]:
    _validate_op(op)
    p = len(lists_of_nums)
    length = len(lists_of_nums[0])
    for buf in lists_of_nums:
        if len(buf) != length:
            raise ValueError("All buffers/pieces in a reduction must have the same length.")

    result: list[float] = []
    for idx in range(length):
        vals = [float(buf[idx]) for buf in lists_of_nums]
        if op == "sum":
            agg = sum(vals)
        elif op == "mean":
            agg = sum(vals) / p
        else:  # op == "max"
            agg = max(vals)
        result.append(_fmt_num(agg))
    return result


def broadcast(buffers, src):
    """Every rank ends with a copy of rank src's buffer."""
    p = _validate_non_empty_ranks(buffers, "buffers")
    src = _validate_rank_index(src, p, "src")
    source_vals = _fmt_list(buffers[src])
    return [list(source_vals) for _ in range(p)]


def reduce(buffers, dst, op="sum"):
    """Combine the buffers element-wise; only rank dst receives the result."""
    p = _validate_non_empty_ranks(buffers, "buffers")
    dst = _validate_rank_index(dst, p, "dst")
    combined = _combine_equal_length(buffers, op)
    out: list[list[float]] = []
    for r in range(p):
        if r == dst:
            out.append(list(combined))
        else:
            out.append(_fmt_list(buffers[r]))
    return out


def all_reduce(buffers, op="sum"):
    """Combine the buffers element-wise; every rank receives the result."""
    p = _validate_non_empty_ranks(buffers, "buffers")
    combined = _combine_equal_length(buffers, op)
    return [list(combined) for _ in range(p)]


def gather(buffers, dst):
    """Rank dst ends with the list of all buffers; every other entry is None."""
    p = _validate_non_empty_ranks(buffers, "buffers")
    dst = _validate_rank_index(dst, p, "dst")
    gathered = [_fmt_list(buf) for buf in buffers]
    return [gathered if r == dst else None for r in range(p)]


def all_gather(buffers):
    """Every rank ends with its own list of all buffers."""
    p = _validate_non_empty_ranks(buffers, "buffers")
    base = [_fmt_list(buf) for buf in buffers]
    return [[list(piece) for piece in base] for _ in range(p)]


def scatter(held, src):
    """held[src] is a list of P pieces; rank i ends with piece i."""
    p = _validate_non_empty_ranks(held, "held")
    src = _validate_rank_index(src, p, "src")
    pieces = held[src]
    if not isinstance(pieces, list) or len(pieces) != p:
        raise ValueError(f"held[{src}] must be a list of {p} pieces.")
    return [_fmt_list(pieces[i]) for i in range(p)]


def reduce_scatter(held, op="sum"):
    """held[r] is rank r's list of P pieces; rank i ends with piece i combined across ranks."""
    p = _validate_non_empty_ranks(held, "held")
    _validate_op(op)
    for r in range(p):
        if not isinstance(held[r], list) or len(held[r]) != p:
            raise ValueError(f"held[{r}] must be a list of {p} pieces.")

    out: list[list[float]] = []
    for i in range(p):
        piece_i_across_ranks = [held[r][i] for r in range(p)]
        out.append(_combine_equal_length(piece_i_across_ranks, op))
    return out


def barrier(arrival_times):
    """Return (release_time, waits) for ranks that arrive at the given times."""
    p = _validate_non_empty_ranks(arrival_times, "arrival_times")
    arrivals = [_fmt_num(t) for t in arrival_times]
    release_time = _fmt_num(max(arrivals))
    waits = [_fmt_num(release_time - t) for t in arrivals]
    return release_time, waits