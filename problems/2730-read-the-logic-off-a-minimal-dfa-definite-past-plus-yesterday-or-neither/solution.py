def _all_nonempty_transformations(delta):
    """Return the set of all state transformations induced by non-empty strings."""
    states = sorted(delta.keys())
    idx = {s: i for i, s in enumerate(states)}
    n = len(states)

    alphabet = set()
    for s in states:
        alphabet.update(delta[s].keys())

    def compose(t1, t2):
        # t1 followed by t2: t2(t1(q))
        return tuple(t2[t1[i]] for i in range(n))

    generators = set()
    for sym in alphabet:
        t = tuple(idx[delta[s][sym]] for s in states)
        generators.add(t)

    seen = set(generators)
    frontier = list(generators)

    while frontier:
        curr = frontier.pop()
        for g in generators:
            nxt = compose(curr, g)
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)

    return states, seen


def _has_two_periodic_states(t):
    """Return True if transformation t maps some set of >= 2 states onto itself bijectively."""
    n = len(t)
    periodic_count = 0

    for start in range(n):
        visited = set()
        curr = start
        while curr not in visited:
            visited.add(curr)
            curr = t[curr]
        # curr is on a cycle; if start is on that cycle (or reaches a cycle), check periodicity
        # A state is periodic iff following t returns to it in >= 1 steps.
        slow = t[start]
        fast = t[t[start]]
        while slow != fast:
            slow = t[slow]
            fast = t[t[fast]]
        # Walk the cycle to mark/count periodic states
        cycle_nodes = set()
        node = slow
        while node not in cycle_nodes:
            cycle_nodes.add(node)
            node = t[node]
        if start in cycle_nodes:
            periodic_count += 1
            if periodic_count >= 2:
                return True

    return False


def forbidden_pairs(delta):
    """Return the sorted list of state pairs (q, q2), q < q2, that form the forbidden configuration."""
    states, transforms = _all_nonempty_transformations(delta)
    n = len(states)

    has_u = [[False] * n for _ in range(n)]   # has_u[i][j]: some non-empty u maps i -> j
    fixes_both = [[False] * n for _ in range(n)]  # fixes_both[i][j]: some non-empty x fixes both i and j

    for t in transforms:
        for i in range(n):
            has_u[i][t[i]] = True

        fixed = [i for i in range(n) if t[i] == i]
        for a_idx in range(len(fixed)):
            i = fixed[a_idx]
            for b_idx in range(a_idx + 1, len(fixed)):
                j = fixed[b_idx]
                fixes_both[i][j] = True

    result = []
    for i in range(n):
        for j in range(i + 1, n):
            if fixes_both[i][j] and has_u[i][j] and has_u[j][i]:
                result.append((states[i], states[j]))

    return result


def is_definite(delta):
    """Return True when no transformation of a non-empty string is permutational."""
    _, transforms = _all_nonempty_transformations(delta)
    for t in transforms:
        if _has_two_periodic_states(t):
            return False
    return True


def classify(delta):
    """Return "definite", "past_yesterday" or "neither"."""
    if is_definite(delta):
        return "definite"
    if not forbidden_pairs(delta):
        return "past_yesterday"
    return "neither"