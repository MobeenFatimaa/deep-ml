import numpy as np


def xgboost_objective(
    gradients: np.ndarray,
    hessians: np.ndarray,
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    lambda_reg: float = 1.0,
    gamma: float = 0.0,
) -> dict:
    """
    Calculate XGBoost objective function components for a potential split.

    Args:
        gradients: First-order gradients for each sample
        hessians: Second-order hessians for each sample
        left_indices: Indices of samples going to left child
        right_indices: Indices of samples going to right child
        lambda_reg: L2 regularization parameter
        gamma: Tree complexity penalty

    Returns:
        Dictionary with 'left_weight', 'right_weight', and 'gain'
    """
    g = np.asarray(gradients, dtype=np.float64)
    h = np.asarray(hessians, dtype=np.float64)
    left_idx = np.asarray(left_indices, dtype=np.intp)
    right_idx = np.asarray(right_indices, dtype=np.intp)

    g_left = np.sum(g[left_idx])
    h_left = np.sum(h[left_idx])

    g_right = np.sum(g[right_idx])
    h_right = np.sum(h[right_idx])

    g_parent = g_left + g_right
    h_parent = h_left + h_right

    left_denom = h_left + lambda_reg
    right_denom = h_right + lambda_reg
    parent_denom = h_parent + lambda_reg

    left_weight = -g_left / left_denom if left_denom != 0.0 else 0.0
    right_weight = -g_right / right_denom if right_denom != 0.0 else 0.0

    left_score = (g_left ** 2) / left_denom if left_denom != 0.0 else 0.0
    right_score = (g_right ** 2) / right_denom if right_denom != 0.0 else 0.0
    parent_score = (g_parent ** 2) / parent_denom if parent_denom != 0.0 else 0.0

    gain = 0.5 * (left_score + right_score - parent_score) - gamma

    return {
        "left_weight": round(float(left_weight), 4),
        "right_weight": round(float(right_weight), 4),
        "gain": round(float(gain), 4),
    }