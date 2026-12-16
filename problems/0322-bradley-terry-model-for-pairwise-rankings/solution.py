from typing import List, Tuple
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function for scalars or NumPy arrays."""
    x = np.asarray(x, dtype=np.float64)
    pos_mask = x >= 0
    out = np.empty_like(x, dtype=np.float64)

    out[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))

    exp_x = np.exp(x[~pos_mask])
    out[~pos_mask] = exp_x / (1.0 + exp_x)

    return out


def fit_bradley_terry(
    comparisons: List[Tuple[int, int]],
    n_items: int,
    learning_rate: float = 0.5,
    n_iterations: int = 100,
) -> np.ndarray:
    """
    Fit Bradley-Terry model parameters using maximum likelihood estimation
    via gradient ascent.

    Args:
        comparisons: List of (winner_idx, loser_idx) tuples
        n_items: Total number of items to rank
        learning_rate: Step size for gradient ascent
        n_iterations: Number of optimization iterations

    Returns:
        np.ndarray: Estimated strength parameters of shape (n_items,),
        centered so their mean (and sum) is 0.
    """
    beta = np.zeros(n_items, dtype=np.float64)
    if n_items <= 0 or not comparisons or n_iterations <= 0:
        return beta

    pairs = np.asarray(comparisons, dtype=np.int64)
    winners = pairs[:, 0]
    losers = pairs[:, 1]

    for _ in range(n_iterations):
        diffs = beta[winners] - beta[losers]
        probs = _sigmoid(diffs)
        residuals = 1.0 - probs  # d/d(diff) log(sigmoid(diff)) = 1 - sigmoid(diff)

        grad = np.zeros(n_items, dtype=np.float64)
        np.add.at(grad, winners, residuals)
        np.add.at(grad, losers, -residuals)

        beta += learning_rate * grad
        beta -= np.mean(beta)

    return beta


if __name__ == "__main__":
    sample_comparisons = [(0, 1), (0, 1), (1, 0)]
    params = fit_bradley_terry(sample_comparisons, n_items=2, learning_rate=0.5, n_iterations=100)
    print("Estimated beta:", np.round(params, 4))