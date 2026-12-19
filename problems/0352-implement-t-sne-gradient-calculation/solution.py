import numpy as np


def tsne_gradient(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Compute the gradient of the t-SNE cost function.

    Args:
        P: (n, n) symmetric numpy array of joint probabilities in high-dimensional space
        Y: (n, d) numpy array of current low-dimensional embedding

    Returns:
        gradient: (n, d) numpy array of gradients for each point, rounded to 4 decimal places
    """
    P_arr = np.asarray(P, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)

    n = Y_arr.shape[0]
    if n == 0:
        return np.zeros_like(Y_arr, dtype=np.float64)

    diff = Y_arr[:, np.newaxis, :] - Y_arr[np.newaxis, :, :]  # (n, n, d)
    dist_sq = np.sum(diff ** 2, axis=-1)  # (n, n)

    inv_dist = 1.0 / (1.0 + dist_sq)
    np.fill_diagonal(inv_dist, 0.0)

    q_sum = np.sum(inv_dist)
    Q = np.zeros_like(inv_dist) if q_sum == 0.0 else inv_dist / q_sum

    weights = (P_arr - Q) * inv_dist
    grad = 4.0 * np.einsum("ij,ijd->id", weights, diff)

    return np.round(grad, 4)