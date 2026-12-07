import numpy as np


def quotient_rule_derivative(g_coeffs: list, h_coeffs: list, x: float) -> float:
    """
    Compute the derivative of f(x) = g(x)/h(x) at point x using the quotient rule.

    Args:
        g_coeffs: Coefficients of numerator polynomial in descending order
        h_coeffs: Coefficients of denominator polynomial in descending order
        x: Point at which to evaluate the derivative

    Returns:
        The derivative value f'(x)
    """
    g_arr = np.asarray(g_coeffs, dtype=np.float64)
    h_arr = np.asarray(h_coeffs, dtype=np.float64)

    g_deriv_coeffs = np.polyder(g_arr) if len(g_arr) > 1 else np.array([0.0])
    h_deriv_coeffs = np.polyder(h_arr) if len(h_arr) > 1 else np.array([0.0])

    g_val = float(np.polyval(g_arr, x)) if len(g_arr) > 0 else 0.0
    h_val = float(np.polyval(h_arr, x)) if len(h_arr) > 0 else 0.0
    g_prime_val = float(np.polyval(g_deriv_coeffs, x))
    h_prime_val = float(np.polyval(h_deriv_coeffs, x))

    if h_val == 0.0:
        raise ZeroDivisionError("Denominator h(x) evaluated to zero at point x.")

    numerator = g_prime_val * h_val - g_val * h_prime_val
    denominator = h_val ** 2

    return float(numerator / denominator)