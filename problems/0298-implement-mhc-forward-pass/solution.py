import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Element-wise sigmoid function."""
    return 1.0 / (1.0 + np.exp(-z))


def mhc_forward(
    x: np.ndarray,
    H_pre_raw: np.ndarray,
    H_post_raw: np.ndarray,
    H_res_raw: np.ndarray,
    layer_output: np.ndarray,
    sinkhorn_iters: int = 5,
) -> np.ndarray:
    """
    Compute mHC forward pass with manifold-constrained mappings.

    The mHC formula is:
        x_out = H_res @ x + H_post.T @ layer_output

    Where:
        - H_pre (not used here, already applied to get layer_output)
        - H_post = 2 * sigmoid(H_post_raw)  (non-negative constraint)
        - H_res = Sinkhorn(exp(H_res_raw))  (doubly stochastic constraint)

    Args:
        x: Hidden states, shape (n, C) where n is num streams
        H_pre_raw: Raw pre-mapping coefficients, shape (1, n) - not used in this step
        H_post_raw: Raw post-mapping coefficients, shape (1, n)
        H_res_raw: Raw residual mapping coefficients, shape (n, n)
        layer_output: Output from layer F, shape (1, C)
        sinkhorn_iters: Number of Sinkhorn iterations

    Returns:
        x_out: Updated hidden states, shape (n, C)
    """
    x_arr = np.asarray(x, dtype=np.float64)
    h_post_raw_arr = np.asarray(H_post_raw, dtype=np.float64)
    h_res_raw_arr = np.asarray(H_res_raw, dtype=np.float64)
    layer_out_arr = np.asarray(layer_output, dtype=np.float64)

    H_post = 2.0 * _sigmoid(h_post_raw_arr)
    H_res = np.exp(h_res_raw_arr)

    for _ in range(sinkhorn_iters):
        H_res = H_res / np.sum(H_res, axis=1, keepdims=True)
        H_res = H_res / np.sum(H_res, axis=0, keepdims=True)

    x_out = H_res @ x_arr + H_post.T @ layer_out_arr
    return x_out