def incremental_mean(Q_prev: float, k: int, R: float) -> float:
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    return float(Q_prev + (1.0 / k) * (R - Q_prev))