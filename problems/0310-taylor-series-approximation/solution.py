from math import factorial
import numpy as np


def taylor_approximation(func_name: str, x: float, n_terms: int) -> float:
    """
    Compute Taylor series approximation for common functions.

    Args:
        func_name: Name of function ('exp', 'sin', 'cos')
        x: Point at which to evaluate
        n_terms: Number of terms in the series

    Returns:
        Taylor series approximation rounded to 6 decimal places
    """
    if n_terms <= 0:
        return 0.0

    x_val = float(x)
    total = 0.0

    if func_name == "exp":
        for k in range(n_terms):
            total += (x_val ** k) / factorial(k)
    elif func_name == "sin":
        for k in range(n_terms):
            power = 2 * k + 1
            total += ((-1) ** k) * (x_val ** power) / factorial(power)
    elif func_name == "cos":
        for k in range(n_terms):
            power = 2 * k
            total += ((-1) ** k) * (x_val ** power) / factorial(power)
    else:
        raise ValueError(
            f"Unsupported func_name: {func_name}. Expected 'exp', 'sin', or 'cos'."
        )

    return round(float(total), 6)