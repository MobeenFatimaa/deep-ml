import numpy as np


def rubric_llm_judge_evaluation(
    judge_scores: list[list[float]],
    criteria_weights: list[float],
    passing_threshold: float = 0.6,
    max_score: float = 5.0,
) -> dict:
    """
    Evaluate LLM response using rubric-based multi-judge scoring.

    Args:
        judge_scores: 2D list where judge_scores[i][j] is judge i's score for criterion j
        criteria_weights: Weights for each criterion (should sum to 1)
        passing_threshold: Minimum normalized score to pass (0 to 1)
        max_score: Maximum possible score for each criterion

    Returns:
        Dictionary with evaluation results
    """
    scores = np.asarray(judge_scores, dtype=np.float64)
    weights = np.asarray(criteria_weights, dtype=np.float64)
    max_s = float(max_score)

    mu = np.mean(scores, axis=0)
    sigma = np.std(scores, axis=0, ddof=0)

    weighted = float(np.dot(weights, mu))
    normalized = float(weighted / max_s)
    passed = bool(normalized >= passing_threshold)

    if scores.shape[0] <= 1:
        agreement = 1.0
    else:
        sigma_bar = float(np.mean(sigma))
        max_std = max_s / 2.0
        agreement = float(max(0.0, 1.0 - (sigma_bar / max_std)))

    return {
        "criterion_scores": [round(float(val), 4) for val in mu],
        "weighted_score": round(weighted, 4),
        "normalized_score": round(normalized, 4),
        "pass_status": passed,
        "judge_agreement": round(agreement, 4),
    }