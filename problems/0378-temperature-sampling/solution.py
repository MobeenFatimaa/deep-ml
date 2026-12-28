import numpy as np


def temperature_sampling(logits: np.ndarray, temperature: float) -> list:
    """
    Compute temperature-scaled softmax probabilities from logits.

    Args:
        logits: 1D numpy array of raw model output scores
        temperature: float controlling distribution sharpness

    Returns:
        List of probabilities after temperature scaling
    """
    logits = np.asarray(logits, dtype=np.float64)

    if temperature <= 0:
        probs = np.zeros_like(logits, dtype=np.float64)
        probs[int(np.argmax(logits))] = 1.0
        return probs.tolist()

    scaled = logits / temperature
    shifted = scaled - np.max(scaled)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores)
    return probs.tolist()