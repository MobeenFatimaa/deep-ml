import numpy as np
from math import erf, sqrt


def ratio_metric(num, den):
    num_arr = np.asarray(num, dtype=np.float64)
    den_arr = np.asarray(den, dtype=np.float64)
    total_den = float(np.sum(den_arr))
    if total_den == 0.0:
        raise ValueError("Sum of denominator must be non-zero.")
    return round(float(np.sum(num_arr)) / total_den, 4)


def delta_method_var(num, den):
    num_arr = np.asarray(num, dtype=np.float64)
    den_arr = np.asarray(den, dtype=np.float64)
    n = num_arr.size
    if n < 2:
        raise ValueError("At least 2 observations are required for ddof=1 variance.")

    mu_n = float(np.mean(num_arr))
    mu_d = float(np.mean(den_arr))
    if mu_d == 0.0:
        raise ValueError("Mean of denominator must be non-zero.")

    r = mu_n / mu_d
    cov_mat = np.cov(num_arr, den_arr, ddof=1)
    var_n = float(cov_mat[0, 0])
    var_d = float(cov_mat[1, 1])
    cov_nd = float(cov_mat[0, 1])

    var_r = (var_n - 2.0 * r * cov_nd + (r ** 2) * var_d) / (n * (mu_d ** 2))
    return float(var_r)


def naive_variance(num, den):
    num_arr = np.asarray(num, dtype=np.float64)
    den_arr = np.asarray(den, dtype=np.float64)
    total_den = float(np.sum(den_arr))
    if total_den == 0.0:
        raise ValueError("Sum of denominator must be non-zero.")

    p = float(np.sum(num_arr)) / total_den
    return float(p * (1.0 - p) / total_den)


def ratio_ab_test(num_a, den_a, num_b, den_b):
    num_a_arr = np.asarray(num_a, dtype=np.float64)
    den_a_arr = np.asarray(den_a, dtype=np.float64)
    num_b_arr = np.asarray(num_b, dtype=np.float64)
    den_b_arr = np.asarray(den_b, dtype=np.float64)

    r_a = float(np.sum(num_a_arr)) / float(np.sum(den_a_arr))
    r_b = float(np.sum(num_b_arr)) / float(np.sum(den_b_arr))
    diff = r_b - r_a

    var_a = delta_method_var(num_a_arr, den_a_arr)
    var_b = delta_method_var(num_b_arr, den_b_arr)
    se = sqrt(var_a + var_b)

    if se == 0.0:
        z = 0.0
        p_val = 1.0
    else:
        z = diff / se
        p_val = 1.0 - erf(abs(z) / sqrt(2.0))

    return (
        round(float(diff), 4),
        round(float(se), 4),
        round(float(z), 4),
        round(float(p_val), 4),
    )