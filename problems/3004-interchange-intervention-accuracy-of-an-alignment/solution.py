import numpy as np

LABELS = ["left", "right", "level"]


def algorithm(x, do=None):
    """Trace of the scale algorithm."""
    do = do or {}
    a, b, c, d = x

    L = do["L"] if "L" in do else a + b
    R = do["R"] if "R" in do else c + d

    O = "left" if L > R else ("right" if R > L else "level")

    return {"L": L, "R": R, "O": O}


def make_network():
    """Creates the provided ReLU network."""
    W1 = np.array([
        [1, 1, 0, 0],
        [-1, -1, 0, 0],
        [0, 0, 1, 1],
        [0, 0, -1, -1],
        [1, 1, 0, 0],
        [0, 0, 1, 1]
    ], dtype=float)

    b1 = np.array([-3, 3, -3, 3, 0, 0], dtype=float)

    W2 = np.array([
        [1, -1, -1, 1, 0, 0],
        [-1, 1, 1, -1, 0, 0]
    ], dtype=float)

    b2 = np.zeros(2)

    W3 = np.array([
        [1, 0],
        [0, 1],
        [-1, -1]
    ], dtype=float)

    b3 = np.array([0, 0, 0.5])

    return {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "W3": W3,
        "b3": b3
    }


def network_run(net, x, patch=None):
    x = np.array(x, dtype=float)

    h = np.maximum(net["W1"] @ x + net["b1"], 0)

    if patch is not None:
        for index, value in patch.items():
            if index < 0 or index >= len(h):
                raise ValueError("Invalid neuron index")
            h[index] = float(value)

    g = np.maximum(net["W2"] @ h + net["b2"], 0)

    z = net["W3"] @ g + net["b3"]

    label = LABELS[int(np.argmax(z))]

    return [round(float(v), 4) for v in h], label


def interchange_outputs(net, base, source, variable, neurons):
    if variable not in ("L", "R"):
        raise ValueError("Variable must be L or R")

    source_values = algorithm(source)
    forced_value = source_values[variable]

    algorithm_output = algorithm(
        base, do={variable: forced_value}
    )["O"]

    source_h, _ = network_run(net, source)

    patch = {
        index: source_h[index]
        for index in neurons
    }

    _, network_output = network_run(net, base, patch)

    return algorithm_output, network_output


def interchange_accuracy(net, pairs, alignment):
    if not pairs:
        raise ValueError("pairs must not be empty")

    results = {}

    for variable, neurons in alignment.items():
        correct = 0

        for base, source in pairs:
            algorithm_output, network_output = interchange_outputs(
                net, base, source, variable, neurons
            )

            if algorithm_output == network_output:
                correct += 1

        results[variable] = round(correct / len(pairs), 4)

    return results