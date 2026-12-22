import numpy as np


def _validate_prompt(prompt):
    if prompt is None or len(prompt) == 0:
        raise ValueError("prompt must be non-empty")
    return int(prompt[-1])


def sample_continuations(P, prompt, length, n, seed):
    """Return n sampled continuations (lists of `length` token ids), drawn in the documented order."""
    curr_start = _validate_prompt(prompt)
    P_arr = np.asarray(P, dtype=float)
    vocab_size = P_arr.shape[1]

    # Precompute cumulative sums per row once; handle exact/floating-point edge cases.
    cdfs = np.cumsum(P_arr, axis=1)
    rng = np.random.default_rng(seed)

    continuations = []
    for _ in range(n):
        curr = curr_start
        seq = []
        for _ in range(length):
            u = rng.random()
            row_cdf = cdfs[curr]
            idx = int(np.searchsorted(row_cdf, u, side="right"))
            if idx >= vocab_size:
                idx = vocab_size - 1
            seq.append(idx)
            curr = idx
        continuations.append(seq)

    return continuations


def diversity(P, prompt, length, n, seed):
    """Return (share of distinct samples, exact entropy in bits of the continuation distribution)."""
    curr_start = _validate_prompt(prompt)
    P_arr = np.asarray(P, dtype=float)
    vocab_size = P_arr.shape[0]

    samples = sample_continuations(P_arr, prompt, length, n, seed)
    if n == 0:
        distinct_share = 0.0
    else:
        distinct_count = len({tuple(seq) for seq in samples})
        distinct_share = distinct_count / n

    # Exact row entropies H(P[i, :]) in bits, ignoring zero-probability entries.
    row_entropies = np.zeros(vocab_size, dtype=float)
    for i in range(vocab_size):
        row = P_arr[i]
        mask = row > 0.0
        if np.any(mask):
            p = row[mask]
            row_entropies[i] = -np.sum(p * np.log2(p))

    # Chain rule: H(X_1, ..., X_L) = sum_{t=0}^{L-1} E[H(X_{t+1} | X_t)]
    dist = np.zeros(vocab_size, dtype=float)
    dist[curr_start] = 1.0

    entropy_bits = 0.0
    for _ in range(length):
        entropy_bits += float(np.dot(dist, row_entropies))
        dist = dist @ P_arr

    return (round(distinct_share, 4), round(entropy_bits, 4))


def loom(P, prompt, b, depth):
    """Return (leaves, coverage) of the tree with the b most likely next tokens at every node."""
    curr_start = _validate_prompt(prompt)
    P_arr = np.asarray(P, dtype=float)
    vocab_size = P_arr.shape[1]

    if depth < 0:
        raise ValueError("depth must be non-negative")

    if depth == 0:
        return [([], round(1.0, 6))], round(1.0, 6)

    branch_cap = max(0, int(b))
    # Each frontier entry: (tokens_list, last_token_id, unrounded_prob)
    frontier = [([], curr_start, 1.0)]

    for _ in range(depth):
        next_frontier = []
        for tokens, last_tok, prob in frontier:
            if branch_cap == 0 or prob == 0.0:
                continue
            row = P_arr[last_tok]
            candidates = [
                (int(tok), float(row[tok]))
                for tok in range(vocab_size)
                if row[tok] > 0.0
            ]
            # Highest probability first; ties broken by smaller token id.
            candidates.sort(key=lambda item: (-item[1], item[0]))
            for tok, tok_prob in candidates[:branch_cap]:
                next_frontier.append((tokens + [tok], tok, prob * tok_prob))
        frontier = next_frontier

    raw_coverage = sum(prob for _, _, prob in frontier)
    coverage = round(float(raw_coverage), 6)

    # Sort leaves by probability rounded to 10 decimals (descending), then token list (ascending).
    frontier.sort(key=lambda item: (-round(item[2], 10), item[0]))
    leaves = [(tokens, round(float(prob), 6)) for tokens, _, prob in frontier]

    return leaves, coverage


def narrow_table(P, gamma):
    """Return the table with every row raised to the power gamma and renormalised."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")

    P_arr = np.asarray(P, dtype=float)
    powered = np.power(P_arr, gamma)
    row_sums = np.sum(powered, axis=1, keepdims=True)
    return np.divide(powered, row_sums, out=np.zeros_like(powered), where=row_sums > 0.0)