import numpy as np


def precision_recall_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute precision-recall pairs for different probability thresholds.

    Args:
        y_true: List of true binary labels (0 or 1)
        y_scores: List of predicted probabilities or confidence scores

    Returns:
        Tuple of (precisions, recalls, thresholds) where each is a list
    """
    y_true_arr = np.asarray(y_true)
    scores_arr = np.asarray(y_scores, dtype=np.float64)

    thresholds_arr = np.unique(scores_arr)[::-1]
    actual_positives = int(np.sum(y_true_arr == 1))

    precisions: list[float] = []
    recalls: list[float] = []

    for thresh in thresholds_arr:
        pred_pos_mask = scores_arr >= thresh
        pred_positives = int(np.sum(pred_pos_mask))
        true_positives = int(np.sum(pred_pos_mask & (y_true_arr == 1)))

        if pred_positives == 0:
            prec = 1.0
        else:
            prec = round(true_positives / pred_positives, 4)

        if actual_positives == 0:
            rec = 0.0
        else:
            rec = round(true_positives / actual_positives, 4)

        precisions.append(prec)
        recalls.append(rec)

    return precisions, recalls, thresholds_arr.tolist()