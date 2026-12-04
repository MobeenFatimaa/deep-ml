import math


def taylor_value(derivs, a, x):
    """Taylor polynomial around a built from derivs = [f(a), f'(a), f''(a), ...], evaluated at x, rounded to 4 decimals."""
    if not derivs:
        raise ValueError("derivs must not be empty")

    dx = float(x) - float(a)
    total = 0.0
    for k, d_k in enumerate(derivs):
        total += (float(d_k) / math.factorial(k)) * (dx ** k)

    return round(total, 4)


def ln_derivatives(n_terms):
    """[f(1), f'(1), ..., f^(n_terms - 1)(1)] for f = ln, as Python ints."""
    if n_terms < 1:
        raise ValueError("n_terms must be at least 1")

    derivs = [0]
    fact = 1
    for k in range(1, n_terms):
        if k > 1:
            fact *= k - 1
        signed = fact if k % 2 == 1 else -fact
        derivs.append(int(signed))

    return derivs


def ln_partial_sums(x, n_terms):
    """Partial sums S_1, ..., S_n_terms of the ln(x) series around 1, each rounded to 4 decimals."""
    if x <= 0 or n_terms < 1:
        raise ValueError("x must be positive and n_terms must be at least 1")

    dx = float(x) - 1.0
    running = 0.0
    partial_sums = []

    for n in range(1, n_terms + 1):
        term = (((-1.0) ** (n + 1)) * (dx ** n)) / n
        running += term
        partial_sums.append(round(running, 4))

    return partial_sums