def fuse_domain_experts(
    expert_scores: dict[str, dict[str, float]],
    domain_weights: dict[str, float],
    fusion_method: str,
) -> float:
    """
    Fuse multiple domain expert models into a single score.

    Args:
        expert_scores: Dict of expert_name -> {domain: score}
        domain_weights: Dict of domain -> importance weight
        fusion_method: 'weighted_average' or 'best_per_domain'

    Returns:
        Overall fused score (weighted by domain importance)
    """
    if fusion_method not in {"best_per_domain", "weighted_average"}:
        raise ValueError(
            f"Unsupported fusion_method: {fusion_method!r}. "
            "Expected 'best_per_domain' or 'weighted_average'."
        )

    total_score = 0.0

    for domain, weight in domain_weights.items():
        scores = [
            float(scores_by_domain.get(domain, 0.0))
            for scores_by_domain in expert_scores.values()
        ]

        if not scores:
            fused_domain = 0.0
        elif fusion_method == "best_per_domain":
            fused_domain = max(scores)
        else:  # 'weighted_average'
            score_sum = sum(scores)
            if score_sum == 0.0:
                fused_domain = 0.0
            else:
                fused_domain = sum(s * s for s in scores) / score_sum

        total_score += float(weight) * fused_domain

    return float(total_score)