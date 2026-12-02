import numpy as np

def covariance_from_joint_pmf(x_values: list, y_values: list, joint_pmf: np.ndarray) -> float:
    """
    Compute the covariance of X and Y from their joint PMF.
    """
    joint_pmf = np.array(joint_pmf)

    # Convert values to numpy arrays
    x = np.array(x_values)
    y = np.array(y_values)

    # Compute marginal probabilities
    px = np.sum(joint_pmf, axis=1)
    py = np.sum(joint_pmf, axis=0)

    # Compute expected values E[X] and E[Y]
    ex = np.sum(x * px)
    ey = np.sum(y * py)

    # Compute expected value E[XY]
    exy = np.sum(joint_pmf * np.outer(x, y))

    # Compute covariance
    return float(exy - ex * ey)