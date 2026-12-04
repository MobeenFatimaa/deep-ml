import numpy as np


def _validate_bounds(m, M):
    if m <= 0 or M < m:
        raise ValueError("m must be > 0 and M must be >= m")


def _raw_matrix(lam, s, beta):
    return np.array(
        [
            [1.0, -float(s)],
            [float(lam), float(beta) - float(lam) * float(s)],
        ],
        dtype=float,
    )


def momentum_matrix(lam, s, beta):
    """The 2x2 heavy-ball iteration matrix R(lambda) as a nested list rounded to 4 decimals."""
    mat = _raw_matrix(lam, s, beta)
    return [
        [round(float(mat[0, 0]), 4), round(float(mat[0, 1]), 4)],
        [round(float(mat[1, 0]), 4), round(float(mat[1, 1]), 4)],
    ]


def momentum_rate(m, M, s, beta):
    """Largest eigenvalue modulus of R(lambda) over lambda in [m, M], rounded to 4 decimals."""
    _validate_bounds(m, M)
    lambdas = np.array([float(m)]) if m == M else np.linspace(m, M, 101)
    max_modulus = max(
        float(np.max(np.abs(np.linalg.eigvals(_raw_matrix(lam, s, beta)))))
        for lam in lambdas
    )
    return round(max_modulus, 4)


def heavy_ball_parameters(m, M):
    """Optimal step and momentum, their rate, and plain gradient descent's best step and rate."""
    _validate_bounds(m, M)
    sqrt_m = np.sqrt(m)
    sqrt_M = np.sqrt(M)

    s_opt = float((2.0 / (sqrt_M + sqrt_m)) ** 2)
    beta_opt = float(((sqrt_M - sqrt_m) / (sqrt_M + sqrt_m)) ** 2)
    rate_opt = momentum_rate(m, M, s_opt, beta_opt)

    gd_step = float(2.0 / (m + M))
    gd_rate = float((M - m) / (M + m))

    return {
        "s": round(s_opt, 4),
        "beta": round(beta_opt, 4),
        "rate": round(rate_opt, 4),
        "gd_step": round(gd_step, 4),
        "gd_rate": round(gd_rate, 4),
    }