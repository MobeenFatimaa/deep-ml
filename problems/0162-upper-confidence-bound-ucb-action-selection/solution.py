import numpy as np


def ucb_action(counts, values, t, c):
    """
    Choose an action using the UCB1 formula.
    Args:
      counts (np.ndarray): Number of times each action has been chosen
      values (np.ndarray): Average reward of each action
      t (int): Current timestep (starts from 1)
      c (float): Exploration coefficient
    Returns:
      int: Index of action to select
    """
    counts_arr = np.asarray(counts, dtype=np.float64)
    values_arr = np.asarray(values, dtype=np.float64)

    bonus = c * np.sqrt(np.log(t) / (counts_arr + 1e-8))
    ucb_values = values_arr + bonus

    return int(np.argmax(ucb_values))