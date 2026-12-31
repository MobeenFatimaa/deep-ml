
import numpy as np


def choose_action(Q, state, n_actions, epsilon, rng):
    """Choose an action using epsilon-greedy policy."""

    # Always draw a random number first
    u = rng.random()

    # Explore: choose a random action
    if u < epsilon:
        return int(rng.integers(n_actions))

    # Exploit: choose the action with the highest Q-value
    # Using strict > preserves the lowest index when values tie
    best_action = 0
    best_value = Q.get((state, 0), 0.0)

    for action in range(1, n_actions):
        value = Q.get((state, action), 0.0)

        if value > best_value:
            best_value = value
            best_action = action

    return best_action


def sarsa_episode(Q, step, root, n_actions, alpha, gamma,
                  epsilon, max_steps, rng):
    """Simulate one episode and update Q using Sarsa."""

    episode = []

    # Start from the root state
    state = root

    # Choose the first action
    action = choose_action(Q, state, n_actions, epsilon, rng)

    for _ in range(max_steps):

        # Simulate one environment step
        reward, next_state, done = step(state, action, rng)

        # Record the experience
        episode.append((state, action, reward))

        if done:
            # Terminal state: target is reward only
            target = reward

            # Update Q-value
            old_value = Q.get((state, action), 0.0)
            Q[(state, action)] = old_value + alpha * (
                target - old_value
            )

            break

        # Choose next action BEFORE updating current Q
        next_action = choose_action(
            Q, next_state, n_actions, epsilon, rng
        )

        # Calculate Sarsa target
        target = reward + gamma * Q.get(
            (next_state, next_action), 0.0
        )

        # Update current Q-value
        old_value = Q.get((state, action), 0.0)

        Q[(state, action)] = old_value + alpha * (
            target - old_value
        )

        # Move to the next state-action pair
        state = next_state
        action = next_action

    return episode


def td_search(step, root, n_actions, n_episodes, alpha,
              gamma, epsilon, max_steps, seed):
    """Run multiple simulated Sarsa episodes and select the best root action."""

    # Create one random number generator
    rng = np.random.default_rng(seed)

    # Initialize action-value dictionary
    Q = {}

    # Simulate multiple episodes from the same root
    for _ in range(n_episodes):
        sarsa_episode(
            Q,
            step,
            root,
            n_actions,
            alpha,
            gamma,
            epsilon,
            max_steps,
            rng
        )

    # Get Q-values for all root actions
    root_q = [
        Q.get((root, action), 0.0)
        for action in range(n_actions)
    ]

    # Select the best action using unrounded values
    best_action = max(
        range(n_actions),
        key=lambda action: root_q[action]
    )

    # Round values to 4 decimal places
    root_q = [round(value, 4) for value in root_q]

    return best_action, root_q
