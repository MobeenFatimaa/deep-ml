import math


def thanksgiving_dish_predictor(
    preference_scores: list[float],
) -> list[float]:
  """
    Predict the probability of choosing each Thanksgiving dish using softmax.
    
    Args:
        preference_scores: List of preference scores for each dish
        (e.g., [turkey_score, stuffing_score, cranberry_score, pie_score])
        
    Returns:
        List of probabilities for each dish
    """
  if not preference_scores:
    return []

  max_score = max(preference_scores)
  exp_scores = [math.exp(score - max_score) for score in preference_scores]
  total_exp = sum(exp_scores)

  return [round(val / total_exp, 4) for val in exp_scores]