import numpy as np


def calculate_portfolio_variance(
    cov_matrix: list[list[float]], weights: list[float]
) -> float:
    """
    Calculate the variance of a portfolio.

    Args:
        cov_matrix (list[list[float]]): Covariance matrix of asset returns.
        weights (list[float]): Portfolio weights.

    Returns:
        float: Portfolio variance.
    """
    sigma = np.asarray(cov_matrix, dtype=float)
    w = np.asarray(weights, dtype=float)

    variance = w.T @ sigma @ w
    return float(variance)