
import numpy as np


def decaying_epsilons(means, n_steps, c):
    """Exploration probabilities using a decaying epsilon schedule."""

    if c <= 0:
        raise ValueError("c must be positive")

    means = np.asarray(means, dtype=float)

    # Calculate the optimal mean
    best_mean = np.max(means)

    # Calculate gaps between the best mean and each arm
    gaps = best_mean - means

    # Find positive gaps only
    positive_gaps = gaps[gaps > 0]

    if len(positive_gaps) == 0:
        raise ValueError("All means are equal; no positive gap exists")

    # Smallest positive gap
    d = np.min(positive_gaps)

    k = len(means)

    # Calculate epsilon for every step
    epsilons = [
        float(min(1.0, (c * k) / (d ** 2 * t)))
        for t in range(1, n_steps + 1)
    ]

    return epsilons


def simulate_regret(means, eps, rng):
    """Simulate epsilon-greedy and calculate cumulative regret."""

    means = np.asarray(means, dtype=float)

    k = len(means)

    # Calculate the gap of each arm
    best_mean = np.max(means)
    gaps = best_mean - means

    # Initialize counts
    pulls = np.zeros(k, dtype=int)
    rewards = np.zeros(k, dtype=int)

    curve = []

    for t in range(1, len(eps) + 1):

        # First try every arm once without exploration
        if t <= k:
            action = t - 1

        else:
            # Always draw a random number
            u = rng.random()

            if u < eps[t - 1]:
                # Exploration: randomly select an arm
                action = int(rng.integers(k))

            else:
                # Exploitation: select arm with highest average reward
                estimates = np.divide(
                    rewards,
                    pulls,
                    out=np.zeros(k, dtype=float),
                    where=pulls != 0
                )

                # np.argmax selects the lowest index on ties
                action = int(np.argmax(estimates))

        # Generate reward
        reward = int(rng.random() < means[action])

        # Update pull and reward counts
        pulls[action] += 1
        rewards[action] += reward

        # Calculate cumulative regret
        regret = np.sum(pulls * gaps)

        curve.append(round(float(regret), 4))

    return curve, pulls.tolist()


def regret_curves(means, n_steps, epsilon, c, seed):
    """Compare greedy, fixed and decaying epsilon-greedy schedules."""

    # Create one shared random generator
    rng = np.random.default_rng(seed)

    # Greedy: epsilon is always zero
    greedy_eps = [0.0] * n_steps

    greedy_curve, _ = simulate_regret(
        means, greedy_eps, rng
    )

    # Fixed epsilon schedule
    fixed_eps = [epsilon] * n_steps

    fixed_curve, _ = simulate_regret(
        means, fixed_eps, rng
    )

    # Decaying epsilon schedule
    decaying_eps = decaying_epsilons(
        means, n_steps, c
    )

    decaying_curve, _ = simulate_regret(
        means, decaying_eps, rng
    )

    # Return all three regret curves
    return {
        "greedy": greedy_curve,
        "fixed": fixed_curve,
        "decaying": decaying_curve
    }
