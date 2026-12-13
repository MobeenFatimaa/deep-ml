from collections import Counter


def empirical_pmf(samples):
    """
    Given an iterable of integer samples, return a list of (value, probability)
    pairs sorted by value ascending.
    """
    sample_list = list(samples)
    total = len(sample_list)
    if total == 0:
        return []

    counts = Counter(sample_list)
    return [(value, count / total) for value, count in sorted(counts.items())]