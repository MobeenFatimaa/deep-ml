import numpy as np


def _as_1d_vector(vec, name):
    arr = np.asarray(vec)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {arr.shape}.")
    return arr


def patch(h_base, h_source, site=None):
    """Copy of h_base with the dimensions in site (None = all) taken from h_source."""
    base = _as_1d_vector(h_base, "h_base")
    source = _as_1d_vector(h_source, "h_source")

    if base.shape[0] != source.shape[0]:
        raise ValueError(
            f"h_base and h_source must have equal length, got {base.shape[0]} and {source.shape[0]}."
        )

    d = base.shape[0]
    out_dtype = np.result_type(base, source)
    out = np.array(base, dtype=out_dtype, copy=True)
    src = np.asarray(source, dtype=out_dtype)

    if site is None:
        return src.copy()

    site_list = list(site)
    for idx in site_list:
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise ValueError(f"Site indices must be integers, got {idx!r}.")
        if idx < 0 or idx >= d:
            raise ValueError(f"Site index {idx} out of bounds for length {d}.")

    if len(site_list) > 0:
        out[site_list] = src[site_list]

    return out


def answers(h, readouts):
    """Dict attribute -> index of the largest entry of W_a h (lowest index on ties)."""
    vec = _as_1d_vector(h, "h")
    result = {}
    for attr, W in readouts.items():
        W_arr = np.asarray(W)
        scores = W_arr @ vec
        result[attr] = int(np.argmax(scores))
    return result


def cause_isolate(H, readouts, target, site=None):
    """{"cause", "isolate", "disentangle"} over all ordered pairs of different entities, rounded to 4 decimals."""
    if target not in readouts:
        raise ValueError(f"target {target!r} is not a key in readouts.")

    H_arr = np.asarray(H)
    if H_arr.ndim != 2 or H_arr.shape[0] < 2:
        raise ValueError("H must be a 2-D array with at least two rows.")

    n = H_arr.shape[0]
    unpatched = [answers(H_arr[e], readouts) for e in range(n)]
    other_attrs = [attr for attr in readouts if attr != target]

    cause_hits = 0
    isolate_hits = 0
    pair_count = 0

    for b in range(n):
        for s in range(n):
            if b == s:
                continue
            pair_count += 1
            patched_vec = patch(H_arr[b], H_arr[s], site=site)
            p_ans = answers(patched_vec, readouts)

            if p_ans[target] == unpatched[s][target]:
                cause_hits += 1

            for attr in other_attrs:
                if p_ans[attr] == unpatched[b][attr]:
                    isolate_hits += 1

    cause = cause_hits / pair_count
    if len(other_attrs) == 0:
        isolate = 1.0
    else:
        isolate = isolate_hits / (pair_count * len(other_attrs))

    disentangle = (cause + isolate) / 2.0

    return {
        "cause": round(cause, 4),
        "isolate": round(isolate, 4),
        "disentangle": round(disentangle, 4),
    }