import numpy as np

_HEAD_ORDER = ("last/linear", "last/bn", "concat/linear", "concat/bn")


def pooled_representations(layer_outputs, last_k=4):
    """Return (last, concat) average-pooled patch representations."""
    if last_k < 1:
        raise ValueError(f"last_k must be at least 1, got {last_k}.")
    if len(layer_outputs) < last_k:
        raise ValueError(
            f"Expected at least {last_k} layers, got {len(layer_outputs)}."
        )

    layers = [np.asarray(layer, dtype=float) for layer in layer_outputs]
    last = layers[-1].mean(axis=1)

    selected_means = [layer.mean(axis=1) for layer in layers[-last_k:]]
    concat = np.concatenate(selected_means, axis=1)
    return last, concat


def head_logits(Z, head, eps=1e-5):
    """Compute linear head logits, optionally applying frozen BN first."""
    Z_arr = np.asarray(Z, dtype=float)
    if "mean" in head and "var" in head:
        mean = np.asarray(head["mean"], dtype=float)
        var = np.asarray(head["var"], dtype=float)
        Z_arr = (Z_arr - mean) / np.sqrt(var + float(eps))

    W = np.asarray(head["W"], dtype=float)
    b = np.asarray(head["b"], dtype=float)
    return Z_arr @ W + b


def linear_evaluation(layer_outputs, labels, heads, last_k=4):
    """Score the four linear-evaluation heads and return (best_name, best_accuracy, accuracies)."""
    last, concat = pooled_representations(layer_outputs, last_k=last_k)
    labels_arr = np.asarray(labels)
    n = last.shape[0]

    if labels_arr.ndim != 1 or len(labels_arr) != n:
        raise ValueError(
            f"Number of labels ({len(labels_arr)}) must match number of images ({n})."
        )

    rep_map = {"last": last, "concat": concat}
    accuracies = {}
    best_name = None
    best_accuracy = -1.0

    for name in _HEAD_ORDER:
        rep_key, _ = name.split("/", 1)
        logits = head_logits(rep_map[rep_key], heads[name])
        preds = np.argmax(logits, axis=1)
        acc = float(np.mean(preds == labels_arr))
        accuracies[name] = acc

        if acc > best_accuracy:
            best_accuracy = acc
            best_name = name

    return best_name, best_accuracy, accuracies