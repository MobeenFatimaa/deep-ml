import numpy as np


def compute_norm(arr: np.ndarray, norm_type: str) -> float:
    """
    Compute the specified norm of the input array.

    'l1', 'l2' and 'linf' are entrywise norms and accept a 1D or 2D array.
    'frobenius' is a matrix norm and must raise a ValueError if arr is not 2D.

    Args:
        arr: Input numpy array (1D or 2D)
        norm_type: Type of norm ('l1', 'l2', 'linf', or 'frobenius')

    Returns:
        The computed norm as a float
    """
    a = np.asarray(arr, dtype=np.float64)

    if norm_type == "l1":
        return float(np.sum(np.abs(a)))
    elif norm_type == "l2":
        return float(np.sqrt(np.sum(a**2)))
    elif norm_type == "linf":
        if a.size == 0:
            return 0.0
        return float(np.max(np.abs(a)))
    elif norm_type == "frobenius":
        if a.ndim != 2:
            raise ValueError(f"Frobenius norm requires a 2D array, got {a.ndim}D.")
        return float(np.sqrt(np.sum(a**2)))
    else:
        raise ValueError(f"Unsupported norm_type: {norm_type!r}")


if __name__ == "__main__":
    mat = np.array([[1, 2], [3, 4]])
    print("frobenius:", round(compute_norm(mat, "frobenius"), 4))
    print("l1:", compute_norm(mat, "l1"))
    print("l2:", round(compute_norm(mat, "l2"), 4))
    print("linf:", compute_norm(mat, "linf"))