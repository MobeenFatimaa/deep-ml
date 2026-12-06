import numpy as np


def matthews_correlation_coefficient(y_true: list, y_pred: list) -> float:
    """
    Calculate the Matthews Correlation Coefficient for binary classification.

    Args:
        y_true: List of actual binary labels (0 or 1)
        y_pred: List of predicted binary labels (0 or 1)

    Returns:
        MCC value rounded to 4 decimal places
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    tp = float(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))
    tn = float(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
    fp = float(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
    fn = float(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))

    numerator = (tp * tn) - (fp * fn)
    denom_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)

    if denom_sq <= 0.0:
        return 0.0

    mcc = numerator / np.sqrt(denom_sq)
    return round(float(mcc), 4)