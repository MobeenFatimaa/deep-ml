def birthday_problem(n: int, days: int = 365) -> float:
    """
    Calculate the probability that at least two people share the same birthday.
    """

    # Handle edge cases
    if n <= 1:
        return 0.0

    if n > days:
        return 1.0

    # Calculate probability that nobody shares a birthday
    probability_no_match = 1.0

    for i in range(n):
        probability_no_match *= (days - i) / days

    # Probability of at least one shared birthday
    probability_match = 1 - probability_no_match

    return round(probability_match, 4)