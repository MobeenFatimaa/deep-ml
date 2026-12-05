import numpy as np


def first_visit_mc_prediction(
    episodes: list[list[tuple[int, float]]],
    n_states: int,
    gamma: float
) -> np.ndarray:
    """
    Estimate state values using First-Visit Monte Carlo prediction.

    Args:
        episodes: List of episodes. Each episode is a list of (state, reward) tuples.
                 The reward at index i is the reward received AFTER leaving state i.
        n_states: Number of states (states are integers 0 to n_states-1)
        gamma: Discount factor

    Returns:
        V: Estimated state values as numpy array of shape (n_states,)
    """
    returns_sum = np.zeros(n_states, dtype=np.float64)
    visit_counts = np.zeros(n_states, dtype=np.int64)

    for episode in episodes:
        if not episode:
            continue

        G = 0.0
        # Because we scan backward from T-1 to 0, overwriting per_episode_G[state]
        # leaves the return from the FIRST (earliest) visit to each state.
        per_episode_G: dict[int, float] = {}

        for t in range(len(episode) - 1, -1, -1):
            state, reward = episode[t]
            G = reward + gamma * G
            per_episode_G[state] = G

        for state, first_G in per_episode_G.items():
            returns_sum[state] += first_G
            visit_counts[state] += 1

    V = np.zeros(n_states, dtype=np.float64)
    visited = visit_counts > 0
    V[visited] = returns_sum[visited] / visit_counts[visited]

    return V