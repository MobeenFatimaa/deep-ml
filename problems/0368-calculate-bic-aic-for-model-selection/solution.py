import numpy as np


def calculate_aic_bic(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> tuple:
    """
    Calculate AIC and BIC for model selection.

    Args:
        y_true: True target values
        y_pred: Predicted values from the model
        k: Number of parameters in the model

    Returns:
        Tuple of (AIC, BIC)
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    n = y_true.shape[0]
    rss = float(np.sum((y_true - y_pred) ** 2))

    log_term = n * np.log(rss / n)
    aic = float(log_term + 2 * k)
    bic = float(log_term + k * np.log(n))

    return (aic, bic)