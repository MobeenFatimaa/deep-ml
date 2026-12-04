import math


def _normalize_probs(candidates, probs, expected_len):
    if not candidates:
        raise ValueError("candidates must not be empty")

    for word in candidates:
        if len(word) != expected_len:
            raise ValueError("all candidate words must have the same length as the guess")

    n = len(candidates)
    if probs is None:
        return [1.0 / n] * n

    if len(probs) != n:
        raise ValueError("probs must have the same length as candidates")

    if any(w < 0 for w in probs):
        raise ValueError("probs must not contain negative weights")

    total = sum(probs)
    if total <= 0:
        raise ValueError("probs weights must sum to a positive value")

    return [w / total for w in probs]


def _feedback(guess, answer):
    n = len(guess)
    result = [None] * n
    remaining = {}

    # Pass 1: exact matches ("G") and leftover answer letter counts
    for i in range(n):
        if guess[i] == answer[i]:
            result[i] = "G"
        else:
            ch = answer[i]
            remaining[ch] = remaining.get(ch, 0) + 1

    # Pass 2: out-of-position matches ("Y") left-to-right, else "."
    for i in range(n):
        if result[i] is None:
            ch = guess[i]
            if remaining.get(ch, 0) > 0:
                result[i] = "Y"
                remaining[ch] -= 1
            else:
                result[i] = "."

    return "".join(result)


def _unrounded_pattern_probs(guess, candidates, probs=None):
    weights = _normalize_probs(candidates, probs, len(guess))
    pattern_probs = {}

    for word, p in zip(candidates, weights):
        pat = _feedback(guess, word)
        pattern_probs[pat] = pattern_probs.get(pat, 0.0) + p

    return {pat: p for pat, p in pattern_probs.items() if p > 0}


def pattern_distribution(guess, candidates, probs=None):
    """Dict feedback pattern -> total probability (rounded to 4 decimals), keys sorted."""
    raw_dist = _unrounded_pattern_probs(guess, candidates, probs)
    return {pat: round(raw_dist[pat], 4) for pat in sorted(raw_dist)}


def guess_entropy(guess, candidates, probs=None):
    """Entropy in bits of the feedback-pattern distribution of guess, rounded to 4 decimals."""
    raw_dist = _unrounded_pattern_probs(guess, candidates, probs)
    entropy = sum(p * math.log2(1.0 / p) for p in raw_dist.values())
    return float(round(entropy, 4))


def best_guess(guesses, candidates, probs=None):
    """(word, entropy) for the guess with the largest entropy; earliest wins a tie."""
    if not guesses:
        raise ValueError("guesses must not be empty")

    best_word = None
    best_ent = float("-inf")

    for word in guesses:
        ent = guess_entropy(word, candidates, probs)
        if ent > best_ent:
            best_ent = ent
            best_word = word

    return (best_word, best_ent)