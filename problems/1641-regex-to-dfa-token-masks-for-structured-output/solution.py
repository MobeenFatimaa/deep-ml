from collections import deque


def _parse_char_class(alt: str, start_idx: int) -> tuple[set[str], int]:
    """Parse '[...]' starting at start_idx (where alt[start_idx] == '[').

    Returns (set_of_chars, index_after_closing_bracket).
    """
    n = len(alt)
    i = start_idx + 1
    chars: set[str] = set()
    tokens: list[str | None] = []

    while i < n and alt[i] != "]":
        if alt[i] == "\\" and i + 1 < n:
            tokens.append(alt[i + 1])
            i += 2
        else:
            tokens.append(alt[i])
            i += 1

    # Advance past ']' if present
    next_idx = i + 1 if i < n and alt[i] == "]" else i

    idx = 0
    m = len(tokens)
    while idx < m:
        tok = tokens[idx]
        if (
            tok is not None
            and idx + 2 < m
            and tokens[idx + 1] == "-"
            and tokens[idx + 2] is not None
        ):
            start_ord = ord(tok)
            end_ord = ord(tokens[idx + 2])  # type: ignore[arg-type]
            if start_ord <= end_ord:
                for code in range(start_ord, end_ord + 1):
                    chars.add(chr(code))
            else:
                chars.add(tok)
                chars.add("-")
                chars.add(tokens[idx + 2])  # type: ignore[arg-type]
            idx += 3
        else:
            if tok is not None:
                chars.add(tok)
            idx += 1

    return chars, next_idx


def _parse_alternatives(pattern: str) -> list[list[tuple[set[str], str | None]]]:
    """Parse top-level '|' alternatives into lists of (char_set, quantifier) atoms."""
    alternatives: list[list[tuple[set[str], str | None]]] = []
    cur_alt: list[tuple[set[str], str | None]] = []

    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "|":
            alternatives.append(cur_alt)
            cur_alt = []
            i += 1
            continue

        if ch == "\\":
            if i + 1 < n:
                atom_chars = {pattern[i + 1]}
                i += 2
            else:
                atom_chars = {"\\"}
                i += 1
        elif ch == "[":
            atom_chars, i = _parse_char_class(pattern, i)
        else:
            atom_chars = {ch}
            i += 1

        quant: str | None = None
        if i < n and pattern[i] in ("*", "+", "?"):
            quant = pattern[i]
            i += 1

        cur_alt.append((atom_chars, quant))

    alternatives.append(cur_alt)
    return alternatives


def compile_regex(pattern):
    """Compile the small regex dialect into a DFA dict with canonical breadth-first state numbering."""
    alternatives = _parse_alternatives(pattern)

    # NFA representation:
    # eps[s] -> set of states reachable via epsilon from s
    # char_edges[s][c] -> set of states reachable from s on character c
    eps: dict[int, set[int]] = {}
    char_edges: dict[int, dict[str, set[int]]] = {}
    alphabet: set[str] = set()
    next_nfa_state = 0

    def new_state() -> int:
        nonlocal next_nfa_state
        sid = next_nfa_state
        next_nfa_state += 1
        eps[sid] = set()
        char_edges[sid] = {}
        return sid

    def add_eps(src: int, dst: int) -> None:
        eps[src].add(dst)

    def add_chars(src: int, dst: int, chars: set[str]) -> None:
        edges = char_edges[src]
        for c in chars:
            alphabet.add(c)
            edges.setdefault(c, set()).add(dst)

    nfa_start = new_state()
    nfa_accept = new_state()

    for alt in alternatives:
        curr = nfa_start
        for atom_chars, quant in alt:
            if quant is None:
                nxt = new_state()
                add_chars(curr, nxt, atom_chars)
                curr = nxt
            elif quant == "?":
                nxt = new_state()
                add_chars(curr, nxt, atom_chars)
                add_eps(curr, nxt)
                curr = nxt
            elif quant == "*":
                loop_s = new_state()
                nxt = new_state()
                add_eps(curr, loop_s)
                add_chars(loop_s, loop_s, atom_chars)
                add_eps(loop_s, nxt)
                curr = nxt
            elif quant == "+":
                s1 = new_state()
                nxt = new_state()
                add_chars(curr, s1, atom_chars)
                add_chars(s1, s1, atom_chars)
                add_eps(s1, nxt)
                curr = nxt

        add_eps(curr, nfa_accept)

    def epsilon_closure(states: set[int] | frozenset[int]) -> frozenset[int]:
        closure = set(states)
        stack = list(states)
        while stack:
            s = stack.pop()
            for nxt in eps.get(s, ()):
                if nxt not in closure:
                    closure.add(nxt)
                    stack.append(nxt)
        return frozenset(closure)

    def move(states: frozenset[int], ch: str) -> set[int]:
        reached: set[int] = set()
        for s in states:
            targets = char_edges.get(s, {}).get(ch)
            if targets:
                reached.update(targets)
        return reached

    sorted_chars = sorted(alphabet)
    start_subset = epsilon_closure({nfa_start})

    subset_to_id: dict[frozenset[int], int] = {start_subset: 0}
    queue: deque[frozenset[int]] = deque([start_subset])
    trans: dict[tuple[int, str], int] = {}

    while queue:
        cur_subset = queue.popleft()
        cur_id = subset_to_id[cur_subset]

        for ch in sorted_chars:
            nxt_subset = epsilon_closure(move(cur_subset, ch))
            if not nxt_subset:
                continue

            if nxt_subset not in subset_to_id:
                subset_to_id[nxt_subset] = len(subset_to_id)
                queue.append(nxt_subset)

            trans[(cur_id, ch)] = subset_to_id[nxt_subset]

    accepting = sorted(
        state_id for subset, state_id in subset_to_id.items() if nfa_accept in subset
    )

    return {
        "n_states": len(subset_to_id),
        "start": 0,
        "accepting": accepting,
        "trans": trans,
    }


def advance(dfa, state, token):
    """State after consuming the token's characters, or None if rejected."""
    if state is None or state < 0 or state >= dfa["n_states"]:
        return None

    trans = dfa["trans"]
    cur = state
    for ch in token:
        nxt = trans.get((cur, ch))
        if nxt is None:
            return None
        cur = nxt
    return cur


def token_masks(dfa, vocab):
    """Per-state list of booleans: which vocabulary tokens are legal from that state."""
    n_states = dfa["n_states"]
    masks: list[list[bool]] = []
    for s in range(n_states):
        row = [advance(dfa, s, tok) is not None for tok in vocab]
        masks.append(row)
    return masks