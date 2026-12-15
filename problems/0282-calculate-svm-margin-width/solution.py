import numpy as np


def svm_margin_width(w: np.ndarray) -> float:
    """
    Calculate the margin width of a linear SVM classifier.

    Parameters:
    w : np.ndarray - weight vector defining the hyperplane

    Returns:
    float - the total margin width
    """
    w_arr = np.asarray(w, dtype=np.float64)
    norm = np.linalg.norm(w_arr)
    return float(2.0 / norm)