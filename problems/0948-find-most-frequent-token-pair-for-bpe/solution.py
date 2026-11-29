from collections import defaultdict


def most_frequent_pair(sequences):
    """
    Args:
        sequences: list[list[int]] - list of token ID sequences
    Returns:
        tuple(int, int) or None - the most frequent adjacent pair, with ties
        broken by first appearance. Returns None if no pair exists.
    """
    counts: dict[tuple[int, int], int] = defaultdict(int)

    for seq in sequences:
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i + 1])
            counts[pair] += 1

    if not counts:
        return None

    best_pair, _ = max(counts.items(), key=lambda item: item[1])
    return best_pair