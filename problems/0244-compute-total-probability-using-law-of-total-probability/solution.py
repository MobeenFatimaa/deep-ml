def law_of_total_probability(priors: dict, conditionals: dict) -> float:
    """
    Compute P(A) using the Law of Total Probability.
    """
    total_probability = 0.0

    for event, prior in priors.items():
        total_probability += prior * conditionals[event]

    return round(total_probability, 4)