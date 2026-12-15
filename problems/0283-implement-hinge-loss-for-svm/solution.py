import numpy as np


def hinge_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute the average hinge loss for SVM classification.

    Args:
        y_true: Array of true labels (-1 or +1)
        y_pred: Array of predicted scores (raw SVM scores)

    Returns:
        Average hinge loss rounded to 4 decimal places
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)

    per_sample_loss = np.maximum(0.0, 1.0 - y_true_arr * y_pred_arr)
    return round(float(np.mean(per_sample_loss)), 4)