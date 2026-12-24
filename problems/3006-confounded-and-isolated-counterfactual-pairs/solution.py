import numpy as np

# ---- Provided code
W1 = np.array([
    [1, 1, 0, 0],
    [-1, -1, 0, 0],
    [0, 0, 1, 1],
    [0, 0, -1, -1],
    [1, 1, 0, 0]
], dtype=float)

B1 = np.array([-7, 7, -7, 7, -2], dtype=float)

W2 = np.array([
    [1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0]
], dtype=float)

B2 = np.array([0, 0.5])


def algorithm(x, do=None):
    do = do or {}
    a, b, c, d = x

    left = do["left"] if "left" in do else (a + b == 7)
    right = do["right"] if "right" in do else (c + d == 7)

    return {
        "left": left,
        "right": right,
        "O": "win" if (left and right) else "lose"
    }


def algorithm_interchange(base, source, variable):
    return algorithm(
        base,
        {variable: algorithm(source)[variable]}
    )["O"]


def network_interchange(base, source, neurons):
    h = np.maximum(W1 @ np.asarray(base, dtype=float) + B1, 0.0)
    h_source = np.maximum(
        W1 @ np.asarray(source, dtype=float) + B1, 0.0
    )

    for i in neurons:
        h[i] = h_source[i]

    lose, win = W2 @ h + B2

    return "win" if win > lose else "lose"


# ---- Implementations

def make_isolated_pairs(bases, donors, variable):
    if variable not in ("left", "right"):
        raise ValueError("variable must be 'left' or 'right'")

    positions = (0, 1) if variable == "left" else (2, 3)

    pairs = []
    seen = set()

    for base in bases:
        base = tuple(base)
        base_trace = algorithm(base)

        for donor in donors:
            source = list(base)

            for index in positions:
                source[index] = donor[index]

            source = tuple(source)

            pair = (base, source)

            if pair in seen:
                continue

            source_trace = algorithm(source)

            # Check 1: Target variable must change
            if base_trace[variable] == source_trace[variable]:
                continue

            # Check 2: Interchange must change the output
            changed_output = algorithm_interchange(
                base, source, variable
            )

            if changed_output == base_trace["O"]:
                continue

            pairs.append(pair)
            seen.add(pair)

    return pairs


def iia(pairs, variable, neurons):
    if not pairs:
        raise ValueError("pairs must not be empty")

    correct = 0

    for base, source in pairs:
        algorithm_output = algorithm_interchange(
            base, source, variable
        )

        network_output = network_interchange(
            base, source, neurons
        )

        if algorithm_output == network_output:
            correct += 1

    return round(correct / len(pairs), 4)


def separation_rate(pairs, site_a, site_b):
    if not pairs:
        raise ValueError("pairs must not be empty")

    different = 0

    for base, source in pairs:
        output_a = network_interchange(
            base, source, site_a
        )

        output_b = network_interchange(
            base, source, site_b
        )

        if output_a != output_b:
            different += 1

    return round(different / len(pairs), 4)