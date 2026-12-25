import numpy as np


def slerp(q0, q1, t):
    # q0, q1: lists of 4 numbers [w, x, y, z]
    # t: float in [0, 1]
    # return: list of 4 floats
    v0 = np.asarray(q0, dtype=np.float64)
    v1 = np.asarray(q1, dtype=np.float64)

    n0 = np.linalg.norm(v0)
    n1 = np.linalg.norm(v1)
    if n0 == 0.0 or n1 == 0.0:
        raise ValueError("Quaternions must be non-zero.")

    v0 = v0 / n0
    v1 = v1 / n1

    dot = float(np.dot(v0, v1))

    # Take the shortest path on the 4D unit hypersphere.
    if dot < 0.0:
        v1 = -v1
        dot = -dot

    dot = float(np.clip(dot, -1.0, 1.0))

    # Fall back to normalized lerp for very small angles to avoid 0/0.
    if dot > 0.9995:
        result = (1.0 - t) * v0 + t * v1
        result = result / np.linalg.norm(result)
        return [float(x) for x in result]

    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * t
    sin_theta = np.sin(theta)

    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0

    result = s0 * v0 + s1 * v1
    return [float(x) for x in result]