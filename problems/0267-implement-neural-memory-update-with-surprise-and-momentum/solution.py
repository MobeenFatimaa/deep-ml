import numpy as np


def neural_memory_update(
    M: np.ndarray,
    S: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    theta: float = 0.1,
    eta: float = 0.9,
    alpha: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """
    Update neural memory using surprise-based learning with momentum and forgetting.

    Args:
        M: Current memory state matrix of shape (d, d)
        S: Current momentum/surprise accumulator of shape (d, d)
        k: Key vector of shape (d,)
        v: Value vector of shape (d,)
        theta: Learning rate for momentary surprise (default: 0.1)
        eta: Momentum decay factor for past surprise (default: 0.9)
        alpha: Forget gate - fraction of old memory to forget (default: 0.01)

    Returns:
        Tuple of (updated_M, updated_S) where:
        - updated_M: New memory state after update
        - updated_S: New momentum state after update
    """
    M_arr = np.asarray(M, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    # 1. Prediction error: e = M @ k - v
    e = M_arr @ k_arr - v_arr

    # 2. Momentary surprise (outer product): G = e @ k^T
    G = np.outer(e, k_arr)

    # 3. Momentum update: S_new = eta * S - theta * G
    S_new = eta * S_arr - theta * G

    # 4. Memory update with forget gate: M_new = (1 - alpha) * M + S_new
    M_new = (1.0 - alpha) * M_arr + S_new

    return np.round(M_new, 4), np.round(S_new, 4)