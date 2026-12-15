import numpy as np


def elo_rating_update(ratings: dict, matches: list, k_factor: float) -> dict:
    """
    Update Elo ratings based on pairwise comparison results.

    Args:
        ratings: Dictionary mapping model names to their current Elo ratings
        matches: List of tuples (model_a, model_b, result) where result is 'a', 'b', or 'draw'
        k_factor: The K-factor controlling rating update magnitude

    Returns:
        Dictionary with updated ratings for all models
    """
    updated = {model: float(rating) for model, rating in ratings.items()}
    k = float(k_factor)

    for model_a, model_b, result in matches:
        r_a = updated[model_a]
        r_b = updated[model_b]

        e_a = 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))
        e_b = 1.0 - e_a

        if result == "a":
            s_a, s_b = 1.0, 0.0
        elif result == "b":
            s_a, s_b = 0.0, 1.0
        elif result == "draw":
            s_a, s_b = 0.5, 0.5
        else:
            raise ValueError(
                f"Invalid match result: {result}. Expected 'a', 'b', or 'draw'."
            )

        updated[model_a] = r_a + k * (s_a - e_a)
        updated[model_b] = r_b + k * (s_b - e_b)

    return updated