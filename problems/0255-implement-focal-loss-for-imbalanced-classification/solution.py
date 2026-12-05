import numpy as np


def focal_loss(y_true, y_pred, gamma=2.0, alpha=None):
    """
    Compute Focal Loss for multi-class classification.

    Args:
        y_true: Ground truth labels as class indices (list or 1D array)
        y_pred: Predicted probabilities (2D array, shape: [n_samples, n_classes])
        gamma: Focusing parameter (default: 2.0)
        alpha: Class weights (optional, list or 1D array of length n_classes)

    Returns:
        float: Average focal loss
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    n_samples = y_true.shape[0]
    if n_samples == 0:
        return 0.0

    eps = 1e-12
    y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)

    # Probability assigned to the ground-truth class for each sample
    p_t = y_pred_clipped[np.arange(n_samples), y_true]

    ce = -np.log(p_t)
    modulating_factor = (1.0 - p_t) ** gamma
    loss = modulating_factor * ce

    if alpha is not None:
        alpha_arr = np.asarray(alpha, dtype=np.float64)
        loss = alpha_arr[y_true] * loss

    return float(np.mean(loss))