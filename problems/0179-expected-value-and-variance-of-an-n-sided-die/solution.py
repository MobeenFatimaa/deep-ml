def dice_statistics(n: int) -> tuple[float, float]:
    """
    Compute the expected value and variance of a fair n-sided die roll.

    Args:
        n: Number of sides on the die (must be >= 1).

    Returns:
        A tuple (expected_value, variance).
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be an integer greater than or equal to 1")

    expected_value = (n + 1) / 2.0
    variance = (n**2 - 1) / 12.0
    return (expected_value, variance)