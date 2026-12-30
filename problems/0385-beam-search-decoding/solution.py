import numpy as np


def beam_search_decode(
    log_probs: np.ndarray, beam_width: int, top_k: int = 1
) -> list:
    """
    Perform beam search decoding over a sequence of log-probability distributions.

    Args:
        log_probs: numpy array of shape (T, V) with log-probabilities at each step
        beam_width: number of beams to maintain at each step
        top_k: number of top sequences to return

    Returns:
        List of (sequence, score) tuples sorted by score descending
    """
    arr = np.asarray(log_probs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D log_probs of shape (T, V), got {arr.shape}")
    if beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {beam_width}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")

    T, V = arr.shape
    if T == 0 or V == 0 or top_k == 0:
        return []

    beams: list[tuple[list[int], float]] = [([], 0.0)]

    for t in range(T):
        step_log_probs = arr[t]
        candidates: list[tuple[list[int], float]] = []

        for seq, score in beams:
            for v in range(V):
                candidates.append((seq + [v], score + float(step_log_probs[v])))

        candidates.sort(key=lambda item: item[1], reverse=True)
        beams = candidates[:beam_width]

    return [(seq, round(score, 4)) for seq, score in beams[:top_k]]