import numpy as np


def pairwise_differences(A, B):
    """Return the (n, m, d) array of A[i] - B[j]."""
    return A[:, None, :] - B[None, :, :]


def pairwise_distances(A, B):
    """Return the (n, m) array of Euclidean distances."""
    differences = pairwise_differences(A, B)

    return np.sqrt(np.sum(differences ** 2, axis=2))


def nearest(A, B):
    """Return for each point of A the position of the closest point of B."""
    distances = pairwise_distances(A, B)

    return np.argmin(distances, axis=1)