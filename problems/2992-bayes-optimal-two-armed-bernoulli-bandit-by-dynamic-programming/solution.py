
import numpy as np
from math import lgamma, exp, log
from functools import lru_cache


# ---- provided
def thompson_prob_arm0(a0, b0, a1, b1):
    """Exact probability that a Beta(a0,b0) sample exceeds Beta(a1,b1)."""

    def log_beta(x, y):
        return lgamma(x) + lgamma(y) - lgamma(x + y)

    total = 0.0

    for i in range(int(round(a0))):
        total += exp(
            log_beta(a1 + i, b1 + b0)
            - log(b0 + i)
            - log_beta(1 + i, b0)
            - log_beta(a1, b1)
        )

    return float(total)


# ---- validation
def validate_inputs(priors, horizon):
    if len(priors) != 2:
        raise ValueError("Exactly two arms are required")

    for a, b in priors:
        if a <= 0 or b <= 0:
            raise ValueError("Beta parameters must be positive")

    if horizon < 1:
        raise ValueError("Horizon must be at least 1")


# ---- helper function
def calculate_values(priors, horizon):
    """Calculate optimal values using memoized dynamic programming."""

    validate_inputs(priors, horizon)

    a0, b0 = priors[0]
    a1, b1 = priors[1]

    @lru_cache(maxsize=None)
    def value(a0, b0, a1, b1, h):

        if h == 0:
            return 0.0

        # Posterior means
        p0 = a0 / (a0 + b0)
        p1 = a1 / (a1 + b1)

        # Pull arm 0
        q0 = (
            p0 * (
                1 + value(a0 + 1, b0, a1, b1, h - 1)
            )
            + (1 - p0) * value(
                a0, b0 + 1, a1, b1, h - 1
            )
        )

        # Pull arm 1
        q1 = (
            p1 * (
                1 + value(a0, b0, a1 + 1, b1, h - 1)
            )
            + (1 - p1) * value(
                a0, b0, a1, b1 + 1, h - 1
            )
        )

        return max(q0, q1)

    # Calculate the values of both possible first actions
    p0 = a0 / (a0 + b0)
    p1 = a1 / (a1 + b1)

    q0 = (
        p0 * (1 + value(a0 + 1, b0, a1, b1, horizon - 1))
        + (1 - p0) * value(
            a0, b0 + 1, a1, b1, horizon - 1
        )
    )

    q1 = (
        p1 * (1 + value(a0, b0, a1 + 1, b1, horizon - 1))
        + (1 - p1) * value(
            a0, b0, a1, b1 + 1, horizon - 1
        )
    )

    return q0, q1


# ---- function 1
def arm_values(priors, horizon):
    """Return optimal expected values for both possible first actions."""

    q0, q1 = calculate_values(priors, horizon)

    return [round(float(q0), 4), round(float(q1), 4)]


# ---- function 2
def bayes_optimal(priors, horizon):
    """Return the optimal expected reward and first arm."""

    q0, q1 = calculate_values(priors, horizon)

    # Arm 1 must exceed arm 0 by more than 1e-12
    if q1 > q0 + 1e-12:
        best_arm = 1
        best_value = q1
    else:
        best_arm = 0
        best_value = q0

    return round(float(best_value), 4), best_arm


# ---- function 3
def policy_value(priors, horizon, policy):
    """Calculate expected reward under a given policy."""

    validate_inputs(priors, horizon)

    a0, b0 = priors[0]
    a1, b1 = priors[1]

    @lru_cache(maxsize=None)
    def value(a0, b0, a1, b1, h):

        if h == 0:
            return 0.0

        # Posterior means
        p0 = a0 / (a0 + b0)
        p1 = a1 / (a1 + b1)

        # Value of pulling arm 0
        q0 = (
            p0 * (
                1 + value(a0 + 1, b0, a1, b1, h - 1)
            )
            + (1 - p0) * value(
                a0, b0 + 1, a1, b1, h - 1
            )
        )

        # Value of pulling arm 1
        q1 = (
            p1 * (
                1 + value(a0, b0, a1 + 1, b1, h - 1)
            )
            + (1 - p1) * value(
                a0, b0, a1, b1 + 1, h - 1
            )
        )

        # Probability of selecting arm 0
        probability = policy(a0, b0, a1, b1, h)

        # Expected value under the given policy
        return probability * q0 + (1 - probability) * q1

    result = value(a0, b0, a1, b1, horizon)

    return round(float(result), 4)
