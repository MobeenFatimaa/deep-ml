def predicted_loss(N, D, p):
    """Return the loss predicted by the scaling law."""
    A = p["A"]
    B = p["B"]
    alpha = p["alpha"]
    beta = p["beta"]
    k = p["k"]
    E = p["E"]

    return float((A / (N ** alpha) + B / (D ** beta)) ** k + E)


def compute_optimal(C, p):
    """Return the (N, D) that minimize the loss with 6 * N * D = C."""
    A = p["A"]
    B = p["B"]
    alpha = p["alpha"]
    beta = p["beta"]

    # Optimal parameter count
    ratio = (A * alpha) / (B * beta)

    N = (
        ratio * (C / 6) ** beta
    ) ** (1 / (alpha + beta))

    # Optimal number of training tokens
    D = C / (6 * N)

    return float(N), float(D)


def growth_per_decade(alpha, beta):
    """Return the growth factors of the best N and D for 10 times the compute."""
    n_growth = 10 ** (beta / (alpha + beta))
    d_growth = 10 ** (alpha / (alpha + beta))

    return round(n_growth, 4), round(d_growth, 4)