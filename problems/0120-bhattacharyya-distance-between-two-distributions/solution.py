import numpy as np


def bhattacharyya_distance(p: list[float], q: list[float]) -> float:
    if not p or not q or len(p) != len(q):
        return 0.0

    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)

    bc = float(np.sum(np.sqrt(np.maximum(0.0, p_arr * q_arr))))
    if bc <= 0.0:
        return float("inf")

    bc = min(bc, 1.0)
    distance = -float(np.log(bc))
    return float(round(distance, 4))