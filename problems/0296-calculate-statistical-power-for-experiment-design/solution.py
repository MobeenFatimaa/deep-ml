import math


def _norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function Phi(x)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf_abramowitz_stegun(p: float) -> float:
    """Approximate inverse standard normal CDF Phi^-1(p) for 0 < p < 1."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must be strictly between 0 and 1.")

    if p < 0.5:
        return -_norm_ppf_abramowitz_stegun(1.0 - p)

    t = math.sqrt(-2.0 * math.log(1.0 - p))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308

    numerator = c0 + c1 * t + c2 * t * t
    denominator = 1.0 + d1 * t + d2 * t * t + d3 * t * t * t
    return t - (numerator / denominator)


def calculate_power(
    effect_size: float,
    sample_size_per_group: int,
    alpha: float = 0.05,
    two_tailed: bool = True,
) -> float:
    """
    Calculate statistical power for a two-sample z-test.

    Parameters:
    effect_size: Cohen's d (standardized effect size)
    sample_size_per_group: Number of observations per group
    alpha: Significance level (default 0.05)
    two_tailed: Whether the test is two-tailed (default True)

    Returns:
    Statistical power as a float rounded to 4 decimal places
    """
    lam = effect_size * math.sqrt(sample_size_per_group / 2.0)

    if two_tailed:
        z_c = _norm_ppf_abramowitz_stegun(1.0 - alpha / 2.0)
        power = 1.0 - _norm_cdf(z_c - lam) + _norm_cdf(-z_c - lam)
    else:
        z_c = _norm_ppf_abramowitz_stegun(1.0 - alpha)
        power = 1.0 - _norm_cdf(z_c - lam)

    return round(power, 4)