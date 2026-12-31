
import numpy as np

# ---- provided
def make_chain(n_states, slip, seed, small=2.0, big=10.0):
    rng = np.random.default_rng(seed)

    def step(state, action):
        if rng.random() < slip:
            action = 1 - action
        if action == 0:
            return small, 0
        if state == n_states - 1:
            return big, state
        return 0.0, state + 1

    return step


def q_learning_run(step, n_states, n_actions, start, epsilon, alpha, gamma, steps, seed):
    rng = np.random.default_rng(seed)
    Q = np.zeros((n_states, n_actions))
    visits = np.zeros((n_states, n_actions), dtype=int)
    state, total = start, 0.0

    for _ in range(steps):
        if rng.random() < epsilon:
            action = int(rng.integers(n_actions))
        else:
            action = int(np.argmax(Q[state]))

        reward, nxt = step(state, action)

        Q[state, action] += alpha * (
            reward + gamma * Q[nxt].max() - Q[state, action]
        )

        visits[state, action] += 1
        total += reward
        state = nxt

    return {
        "total_reward": round(float(total), 4),
        "visits": visits.tolist()
    }

# ---- end provided


def optimistic_model(counts, reward_sums, trans_counts, m, r_max):
    """Build the optimistic transition and reward models."""

    counts = np.asarray(counts)
    reward_sums = np.asarray(reward_sums, dtype=float)
    trans_counts = np.asarray(trans_counts)

    S, A = counts.shape
    P = np.zeros((S + 1, A, S + 1), dtype=float)
    R = np.zeros((S + 1, A), dtype=float)

    # Construct model for real states
    for s in range(S):
        for a in range(A):

            if counts[s, a] >= m:
                P[s, a, :S] = trans_counts[s, a] / counts[s, a]
                R[s, a] = reward_sums[s, a] / counts[s, a]

            else:
                P[s, a, S] = 1.0
                R[s, a] = r_max

    # Extra absorbing state
    P[S, :, S] = 1.0
    R[S, :] = r_max

    return P, R


def plan(P, R, gamma, tol=1e-10):
    """Calculate optimal Q-values using value iteration."""

    n_states, n_actions, _ = P.shape

    Q = np.zeros((n_states, n_actions), dtype=float)

    while True:
        V = np.max(Q, axis=1)

        new_Q = R + gamma * np.sum(
            P * V[None, None, :],
            axis=2
        )

        difference = np.max(np.abs(new_Q - Q))
        Q = new_Q

        if difference < tol:
            break

    return Q


def rmax_run(step, n_states, n_actions, start,
             m, r_max, gamma, steps):
    """Run the R-max algorithm."""

    counts = np.zeros((n_states, n_actions), dtype=int)
    reward_sums = np.zeros((n_states, n_actions), dtype=float)

    trans_counts = np.zeros(
        (n_states, n_actions, n_states),
        dtype=int
    )

    visits = np.zeros((n_states, n_actions), dtype=int)

    state = start
    total_reward = 0.0
    known_at = None

    # Initial planning
    P, R = optimistic_model(
        counts, reward_sums, trans_counts, m, r_max
    )
    Q = plan(P, R, gamma)

    for t in range(1, steps + 1):

        # Greedy action with tolerance-based tie breaking
        best_value = np.max(Q[state])
        action = int(np.where(
            best_value - Q[state] <= 1e-6
        )[0][0])

        # Environment interaction
        reward, next_state = step(state, action)

        total_reward += reward
        visits[state, action] += 1

        # Record samples only for unknown pairs
        if counts[state, action] < m:

            counts[state, action] += 1
            reward_sums[state, action] += reward
            trans_counts[state, action, next_state] += 1

            # Replan when a pair becomes known
            if counts[state, action] == m:

                if known_at is None and np.all(counts >= m):
                    known_at = t

                P, R = optimistic_model(
                    counts,
                    reward_sums,
                    trans_counts,
                    m,
                    r_max
                )

                Q = plan(P, R, gamma)

        state = next_state

    # Extract final greedy policy
    policy = []

    for s in range(n_states):
        best_value = np.max(Q[s])

        action = int(np.where(
            best_value - Q[s] <= 1e-6
        )[0][0])

        policy.append(action)

    return {
        "total_reward": round(float(total_reward), 4),
        "visits": visits.tolist(),
        "known_at": known_at,
        "policy": policy
    }
