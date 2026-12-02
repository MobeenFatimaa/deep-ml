import math

def negative_binomial_pmf(k: int, r: int, p: float) -> float:
    """
    Calculate the probability of observing exactly k failures
    before achieving r successes in independent Bernoulli trials.
    """
    if p == 1:
        return 1.0 if k == 0 else 0.0

    # Negative Binomial PMF
    probability = (
        math.comb(k + r - 1, k)
        * (p ** r)
        * ((1 - p) ** k)
    )

    return round(probability, 5)