import math

def hypergeometric_pmf(N: int, K: int, n: int, k: int) -> float:
    """
    Calculate the PMF of the hypergeometric distribution.
    """
    # Check valid range of successes
    if k < max(0, n - (N - K)) or k > min(n, K):
        return 0.0

    # Hypergeometric PMF
    probability = (
        math.comb(K, k) *
        math.comb(N - K, n - k)
    ) / math.comb(N, n)

    return round(probability, 4)