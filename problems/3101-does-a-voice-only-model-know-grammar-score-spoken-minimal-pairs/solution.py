import numpy as np


def sequence_score(log_probs, weights, normalize):
    """Return the weighted log-probability of a recording, averaged or summed over frames."""
    log_probs = np.asarray(log_probs, dtype=float)
    weights = np.asarray(weights, dtype=float)

    # Weighted mean across codebooks
    frame_scores = np.average(log_probs, axis=1, weights=weights)

    # Average or sum across frames
    if normalize:
        return float(np.mean(frame_scores))

    return float(np.sum(frame_scores))


def pair_accuracy(pairs, weights, normalize=True):
    """Return the percentage of pairs in which the good recording scores higher."""
    correct = 0

    for good, bad in pairs:
        good_score = sequence_score(good, weights, normalize)
        bad_score = sequence_score(bad, weights, normalize)

        difference = good_score - bad_score

        if abs(difference) < 1e-9:
            correct += 0.5
        elif difference > 0:
            correct += 1

    return round((correct / len(pairs)) * 100, 2)


def chance_corrected(accuracy, n_choices):
    """Return the accuracy rescaled so that guessing is 0 and perfect is 1."""
    chance = 100 / n_choices

    return round((accuracy - chance) / (100 - chance), 4)