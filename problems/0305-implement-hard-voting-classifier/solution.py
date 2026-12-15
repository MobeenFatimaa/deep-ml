from collections import Counter


def hard_voting_classifier(predictions: list[list[int]]) -> list[int]:
    """
    Implement a hard voting classifier using majority vote.

    Args:
        predictions: 2D list where predictions[i][j] is classifier i's prediction for sample j

    Returns:
        List of final predictions using majority vote
    """
    if not predictions or not predictions[0]:
        return []

    num_samples = len(predictions[0])
    final_predictions: list[int] = []

    for j in range(num_samples):
        votes = [classifier_preds[j] for classifier_preds in predictions]
        counts = Counter(votes)
        winner = min(counts.keys(), key=lambda label: (-counts[label], label))
        final_predictions.append(winner)

    return final_predictions