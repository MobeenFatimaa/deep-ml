import numpy as np


def law_of_large_numbers(
    n_samples: int,
    population_mean: float,
    population_std: float,
) -> float:
    """
    Demonstrate the Law of Large Numbers by computing the sample mean.

    Args:
        n_samples: Total number of samples to draw from the distribution
        population_mean: The true mean of the population distribution
        population_std: The true standard deviation of the population distribution

    Returns:
        The sample mean
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    if population_std < 0:
        raise ValueError("population_std must be non-negative")

    samples = np.random.normal(
        loc=population_mean,
        scale=population_std,
        size=n_samples,
    )
    return float(np.mean(samples))
    