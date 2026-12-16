def pairwise_preference_judge(comparisons: list, criteria_weights: dict, tie_threshold: float) -> dict:
    """
    Analyze pairwise comparisons between LLM responses across multiple criteria.

    Args:
        comparisons: List of comparison dicts with 'id', 'scores_a', 'scores_b'
        criteria_weights: Dict mapping criterion names to importance weights
        tie_threshold: Maximum difference to declare a tie

    Returns:
        Dict with 'results', 'win_rate_a', 'win_rate_b', 'tie_rate', 'avg_margin'
    """
    if not comparisons:
        return {
            "results": [],
            "win_rate_a": 0.0,
            "win_rate_b": 0.0,
            "tie_rate": 0.0,
            "avg_margin": 0.0,
        }

    total_weight = sum(criteria_weights.values()) if criteria_weights else 0.0
    if total_weight == 0.0:
        norm_weights = {k: 0.0 for k in criteria_weights}
    else:
        norm_weights = {k: w / total_weight for k, w in criteria_weights.items()}

    results = []
    wins_a = 0
    wins_b = 0
    ties = 0
    margins = []

    for comp in comparisons:
        scores_a = comp.get("scores_a", {})
        scores_b = comp.get("scores_b", {})

        weighted_a = sum(scores_a.get(c, 0.0) * weight for c, weight in norm_weights.items())
        weighted_b = sum(scores_b.get(c, 0.0) * weight for c, weight in norm_weights.items())

        diff = weighted_a - weighted_b
        margin = abs(diff)
        margins.append(margin)

        if margin <= tie_threshold:
            winner = "tie"
            ties += 1
        elif diff > 0:
            winner = "A"
            wins_a += 1
        else:
            winner = "B"
            wins_b += 1

        results.append({
            "id": comp["id"],
            "winner": winner,
            "margin": round(margin, 4),
        })

    n = len(comparisons)
    return {
        "results": results,
        "win_rate_a": round(wins_a / n, 4),
        "win_rate_b": round(wins_b / n, 4),
        "tie_rate": round(ties / n, 4),
        "avg_margin": round(sum(margins) / n, 4),
    }


if __name__ == "__main__":
    sample_comparisons = [
        {"id": 1, "scores_a": {"quality": 8, "relevance": 7}, "scores_b": {"quality": 6, "relevance": 8}},
        {"id": 2, "scores_a": {"quality": 5, "relevance": 6}, "scores_b": {"quality": 7, "relevance": 8}},
    ]
    weights = {"quality": 0.6, "relevance": 0.4}
    output = pairwise_preference_judge(sample_comparisons, weights, tie_threshold=0.5)
    print(output)