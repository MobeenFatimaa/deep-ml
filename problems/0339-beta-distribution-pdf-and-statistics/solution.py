import math


def beta_distribution_stats(x: float, alpha: float, beta_param: float) -> dict:
    """
    Compute Beta distribution statistics.
    """
    if alpha <= 0 or beta_param <= 0:
        raise ValueError("alpha and beta_param must be positive")

    total = alpha + beta_param
    mean = alpha / total
    variance = (alpha * beta_param) / ((total ** 2) * (total + 1.0))

    if 0.0 < x < 1.0:
        log_beta = math.lgamma(alpha) + math.lgamma(beta_param) - math.lgamma(total)
        log_pdf = (
            (alpha - 1.0) * math.log(x)
            + (beta_param - 1.0) * math.log(1.0 - x)
            - log_beta
        )
        pdf = math.exp(log_pdf)
    else:
        pdf = 0.0

    return {
        "pdf": round(pdf, 4),
        "mean": round(mean, 4),
        "variance": round(variance, 4),
    }