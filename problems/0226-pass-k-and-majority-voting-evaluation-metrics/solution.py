import math
from collections import Counter
import numpy as np


def pass_at_1(responses_correct: np.ndarray) -> float:
    """
    Compute pass@1 by averaging correctness.

    Args:
        responses_correct: Boolean array for each response

    Returns:
        pass@1 score
    """
    arr = np.asarray(responses_correct, dtype=bool)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr))


def majority_voting(responses: list[str]) -> str:
    """
    Return the most common response.
    Ties are broken by the response that appears first in `responses`.

    Args:
        responses: List of response strings

    Returns:
        Most frequent response
    """
    if not responses:
        return ""

    counts = Counter(responses)
    max_count = max(counts.values())

    for resp in responses:
        if counts[resp] == max_count:
            return resp

    return responses[0]


def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Compute unbiased pass@k from n samples with c correct.

    Formula: pass@k = 1 - C(n-c, k) / C(n, k)

    Args:
        n: Total samples
        c: Correct samples
        k: k in pass@k

    Returns:
        Estimated pass@k
    """
    if k <= 0 or n <= 0 or c <= 0:
        return 0.0
    if k > n or (n - c) < k:
        return 1.0

    # Compute prod_{i=0}^{k-1} (n - c - i) / (n - i) iteratively to avoid large factorials
    prob_all_wrong = 1.0
    for i in range(k):
        prob_all_wrong *= (n - c - i) / (n - i)

    return float(1.0 - prob_all_wrong)