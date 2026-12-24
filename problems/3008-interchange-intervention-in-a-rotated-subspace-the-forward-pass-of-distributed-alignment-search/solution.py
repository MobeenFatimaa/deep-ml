import numpy as np


def rotated_interchange(h_base, h_source, R, k, tol=1e-8):
    h_base = np.asarray(h_base, dtype=float)
    h_source = np.asarray(h_source, dtype=float)
    R = np.asarray(R, dtype=float)

    # Validate vector dimensions
    if h_base.ndim != 1 or h_source.ndim != 1:
        raise ValueError("Hidden vectors must be 1-D arrays")

    if len(h_base) != len(h_source):
        raise ValueError("Hidden vectors must have equal length")

    d = len(h_base)

    # Validate rotation matrix dimensions
    if R.ndim != 2 or R.shape != (d, d):
        raise ValueError("R must be a d x d matrix")

    # Validate k
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be an integer")

    if k < 0 or k > d:
        raise ValueError("k must be between 0 and d")

    # Validate orthogonality
    if not np.allclose(R @ R.T, np.eye(d), atol=tol, rtol=0):
        raise ValueError("R must be orthogonal")

    # Rotate both hidden vectors
    z_base = R @ h_base
    z_source = R @ h_source

    # Copy first k rotated coordinates from source
    z_new = z_base.copy()
    z_new[:k] = z_source[:k]

    # Rotate back to original hidden space
    return R.T @ z_new


def intervened_logits(net, x_base, x_source, R, k):
    x_base = np.asarray(x_base, dtype=float)
    x_source = np.asarray(x_source, dtype=float)

    # Compute hidden vectors
    h_base = net["W1"] @ x_base + net["b1"]
    h_source = net["W1"] @ x_source + net["b1"]

    # Apply rotated interchange
    h_new = rotated_interchange(h_base, h_source, R, k)

    # Continue forward pass
    g = np.maximum(net["W2"] @ h_new + net["b2"], 0)

    logits = net["W3"] @ g + net["b3"]

    return np.asarray(logits, dtype=float)


def interchange_accuracy(net, R, k, pairs, labels):
    if len(pairs) == 0:
        raise ValueError("pairs must not be empty")

    if len(pairs) != len(labels):
        raise ValueError("pairs and labels must have equal length")

    correct = 0

    for (x_base, x_source), label in zip(pairs, labels):
        logits = intervened_logits(
            net, x_base, x_source, R, k
        )

        prediction = int(np.argmax(logits))

        if prediction == label:
            correct += 1

    return round(float(correct / len(pairs)), 4)