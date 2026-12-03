import numpy as np

def compute_roc_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute ROC curve points (FPR, TPR) for binary classification.
    """

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)

    # Get unique thresholds in descending order
    thresholds = np.sort(np.unique(y_scores))[::-1]

    # Add infinity to represent no positive predictions
    thresholds = np.append(np.inf, thresholds)

    # Count positive and negative samples
    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    fpr = []
    tpr = []

    for threshold in thresholds:
        # Predict positive for scores >= threshold
        y_pred = (y_scores >= threshold)

        # Calculate true positives and false positives
        TP = np.sum((y_pred == 1) & (y_true == 1))
        FP = np.sum((y_pred == 1) & (y_true == 0))

        # Calculate TPR and FPR, handling division by zero
        tpr.append(TP / P if P > 0 else 0.0)
        fpr.append(FP / N if N > 0 else 0.0)

    return fpr, tpr