import numpy as np


def follow_chain(tables, start, chain):
    """Entry reached from start after the lookups in chain (table indices, left to right)."""
    curr = int(start)
    for k in chain:
        curr = int(tables[k][curr])
    return curr


def table_weights(tables):
    """Array of shape (K, V, V): W[k, i, j] = 1 when tables[k][i] == j."""
    K = len(tables)
    V = len(tables[0]) if K > 0 else 0
    W = np.zeros((K, V, V), dtype=float)
    for k, table in enumerate(tables):
        entries = np.asarray(table, dtype=int)
        W[k, np.arange(V), entries] = 1.0
    return W


def layer_update(W, state, pending):
    """One layer application: apply the first pending table, or pass the state through."""
    state_arr = np.array(state, dtype=float, copy=True)
    pending_list = list(pending)
    if not pending_list:
        return state_arr, []

    k = pending_list[0]
    new_state = state_arr @ W[k]
    return new_state, pending_list[1:]


def serial_depth(prelude, middle, coda, passes):
    """Return (stored layers, layer applications) when the middle block runs passes times."""
    if prelude < 0 or middle < 0 or coda < 0 or passes < 1:
        raise ValueError("Layer counts must be non-negative and passes must be >= 1")

    stored = prelude + middle + coda
    applied = prelude + middle * passes + coda
    return stored, applied


def run_stack(tables, start, chain, depth):
    """Apply layer_update depth times from the one-hot state of start; return (entry, left)."""
    if not tables:
        raise ValueError("tables must be non-empty")
    V = len(tables[0])
    W = table_weights(tables)

    state = np.zeros(V, dtype=float)
    state[int(start)] = 1.0
    pending = list(chain)

    for _ in range(depth):
        state, pending = layer_update(W, state, pending)

    entry = int(np.argmax(state))
    return entry, len(pending)


def accuracy_by_hops(tables, questions, depth):
    """Mean expected credit of the toy per chain length, as a dict with increasing keys."""
    if not questions:
        return {}

    W = table_weights(tables)
    V = W.shape[1] if W.size > 0 else 0
    grouped_credits = {}

    for q in questions:
        start = int(q["start"])
        chain = list(q["chain"])
        options = list(q["options"])
        target = follow_chain(tables, start, chain)

        if target not in options:
            raise ValueError("Correct answer is not among the options")

        state = np.zeros(V, dtype=float)
        state[start] = 1.0
        pending = list(chain)

        for _ in range(depth):
            state, pending = layer_update(W, state, pending)

        if len(pending) == 0:
            pred = int(np.argmax(state))
            credit = 1.0 if pred == target else 0.0
        else:
            credit = 1.0 / len(options)

        hop_len = len(chain)
        grouped_credits.setdefault(hop_len, []).append(credit)

    return {
        hop_len: round(float(np.mean(credits)), 4)
        for hop_len, credits in sorted(grouped_credits.items())
    }