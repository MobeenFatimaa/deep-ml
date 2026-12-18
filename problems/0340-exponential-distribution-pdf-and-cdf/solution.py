import numpy as np


def exponential_distribution(x: list, lam: float) -> dict:
    """
    Compute exponential distribution properties.
    """
    if lam is None or lam <= 0:
        return {
            "pdf": None,
            "cdf": None,
            "mean": None,
            "variance": None,
        }

    arr = np.asarray(x, dtype=float)
    pdf_vals = np.zeros_like(arr, dtype=float)
    cdf_vals = np.zeros_like(arr, dtype=float)

    mask = arr >= 0.0
    if np.any(mask):
        exp_term = np.exp(-lam * arr[mask])
        pdf_vals[mask] = lam * exp_term
        cdf_vals[mask] = 1.0 - exp_term

    mean = 1.0 / lam
    variance = 1.0 / (lam ** 2)

    return {
        "pdf": [round(float(v), 4) for v in pdf_vals],
        "cdf": [round(float(v), 4) for v in cdf_vals],
        "mean": round(float(mean), 4),
        "variance": round(float(variance), 4),
    }