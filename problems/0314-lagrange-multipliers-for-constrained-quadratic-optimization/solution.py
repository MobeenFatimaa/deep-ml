import numpy as np


def lagrange_optimize(
    Q: np.ndarray, c: np.ndarray, a: np.ndarray, b: float
) -> dict:
    """
    Solve constrained quadratic optimization using Lagrange multipliers.

    Minimize: f(x) = (1/2) x^T Q x + c^T x
    Subject to: a^T x = b

    Args:
        Q: 2x2 symmetric positive definite matrix
        c: 2-element vector (linear coefficients)
        a: 2-element vector (constraint coefficients)
        b: scalar (constraint value)

    Returns:
        Dictionary with 'x', 'lambda', and 'objective' keys
    """
    Q_arr = np.asarray(Q, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64).reshape(2)
    a_arr = np.asarray(a, dtype=np.float64).reshape(2)
    b_val = float(b)

    kkt_matrix = np.array(
        [
            [Q_arr[0, 0], Q_arr[0, 1], -a_arr[0]],
            [Q_arr[1, 0], Q_arr[1, 1], -a_arr[1]],
            [a_arr[0], a_arr[1], 0.0],
        ],
        dtype=np.float64,
    )
    rhs = np.array([-c_arr[0], -c_arr[1], b_val], dtype=np.float64)

    solution = np.linalg.solve(kkt_matrix, rhs)
    x_opt = solution[:2]
    lam_opt = float(solution[2])

    obj_opt = float(0.5 * (x_opt @ Q_arr @ x_opt) + (c_arr @ x_opt))

    return {
        "x": [round(float(val), 4) for val in x_opt],
        "lambda": round(lam_opt, 4),
        "objective": round(obj_opt, 4),
    }