import numpy as np

def unified_task_handler(state_features: np.ndarray, task_weights: np.ndarray, task_id: int, epsilon: float = 0.0) -> dict:
    """
    Compute task-conditioned action values and epsilon-greedy action probabilities.
    """

    # Get the weight vector for the specified task
    weights = task_weights[task_id]

    # Calculate Q-values using the dot product
    q_values = np.dot(state_features, weights)

    # Select the greedy action (lowest index in case of ties)
    greedy_action = int(np.argmax(q_values))

    # Initialize epsilon-greedy action probabilities
    num_actions = len(q_values)
    action_probs = np.full(num_actions, epsilon / num_actions)

    # Assign the remaining probability to the greedy action
    action_probs[greedy_action] += 1.0 - epsilon

    return {
        'q_values': q_values,
        'greedy_action': greedy_action,
        'action_probs': action_probs
    }