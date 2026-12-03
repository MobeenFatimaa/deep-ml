import numpy as np

def n_step_td_prediction(
    episodes: list[list[tuple[int, float]]],
    n_states: int,
    n: int,
    gamma: float,
    alpha: float
) -> np.ndarray:
    """
    Perform n-step TD prediction to estimate state values.
    """

    # Initialize state values to zero
    V = np.zeros(n_states)

    # Process each episode
    for episode in episodes:
        T = len(episode)

        # Update values after every step
        for t in range(T):
            G = 0.0

            # Calculate n-step return
            for k in range(n):
                if t + k >= T:
                    break

                reward = episode[t + k][1]
                G += (gamma ** k) * reward

            # Bootstrap if n steps do not reach episode termination
            if t + n < T:
                next_state = episode[t + n][0]
                G += (gamma ** n) * V[next_state]

            # Update the value of the current state
            state = episode[t][0]
            V[state] += alpha * (G - V[state])

    return V