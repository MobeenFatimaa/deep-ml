import numpy as np


def kv_cache_attention_step(
    x_new: np.ndarray,
    W_Q: np.ndarray,
    W_K: np.ndarray,
    W_V: np.ndarray,
    cache: tuple,
) -> tuple:
    """
    Perform a single attention step with KV caching.

    Args:
        x_new: New token embedding, shape (d_model,)
        W_Q: Query projection matrix, shape (d_model, d_k)
        W_K: Key projection matrix, shape (d_model, d_k)
        W_V: Value projection matrix, shape (d_model, d_v)
        cache: Tuple (K_cache, V_cache) or None if first step

    Returns:
        Tuple (output, updated_cache)
    """
    x_new = np.asarray(x_new, dtype=np.float64)
    W_Q = np.asarray(W_Q, dtype=np.float64)
    W_K = np.asarray(W_K, dtype=np.float64)
    W_V = np.asarray(W_V, dtype=np.float64)

    # 1. Project new token: shapes (d_k,), (d_k,), (d_v,)
    q = x_new @ W_Q
    k = x_new @ W_K
    v = x_new @ W_V

    # Reshape to (1, d) so they can be stacked as rows
    k_row = k[None, :]
    v_row = v[None, :]

    # 2. Update KV cache
    if cache is None:
        K_new = k_row
        V_new = v_row
    else:
        K_cache, V_cache = cache
        K_new = np.vstack([K_cache, k_row])
        V_new = np.vstack([V_cache, v_row])

    # 3. Scaled dot-product scores against all cached keys: shape (seq_len,)
    d_k = K_new.shape[1]
    scores = (K_new @ q) / np.sqrt(d_k)

    # 4. Numerically stable softmax
    shifted = scores - np.max(scores)
    exp_scores = np.exp(shifted)
    weights = exp_scores / np.sum(exp_scores)

    # 5. Weighted sum of cached values: shape (d_v,)
    output = weights @ V_new

    return output, (K_new, V_new)