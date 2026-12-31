
import numpy as np


def best_response(payoff, opponent_strategy, player):
    """Return the lowest-index pure best response, handling near-ties."""

    A = np.asarray(payoff, dtype=float)
    strategy = np.asarray(opponent_strategy, dtype=float)

    if player == "row":
        values = A @ strategy
        best_value = np.max(values)
        tied = np.where(best_value - values <= 1e-9)[0]

    elif player == "col":
        values = strategy @ A
        best_value = np.min(values)
        tied = np.where(values - best_value <= 1e-9)[0]

    else:
        raise ValueError("player must be 'row' or 'col'")

    return int(tied[0])


def _game_metrics(payoff, row_avg, col_avg):
    """Calculate lower, upper, and exploitability from mixed strategies."""

    A = np.asarray(payoff, dtype=float)

    lower = float(np.min(row_avg @ A))
    upper = float(np.max(A @ col_avg))

    exploitability = upper - lower

    return (
        round(lower, 4),
        round(upper, 4),
        round(exploitability, 4)
    )


def _make_result(payoff, row_counts, col_counts,
                 row_history, col_history):
    """Build the common output dictionary."""

    row_avg = row_counts / np.sum(row_counts)
    col_avg = col_counts / np.sum(col_counts)

    lower, upper, exploitability = _game_metrics(
        payoff, row_avg, col_avg
    )

    return {
        "row_avg": np.round(row_avg, 4).tolist(),
        "col_avg": np.round(col_avg, 4).tolist(),
        "lower": lower,
        "upper": upper,
        "exploitability": exploitability,
        "row_history": row_history,
        "col_history": col_history
    }


def fictitious_play(payoff, iterations, init_row=0, init_col=0):
    """Run simultaneous fictitious play."""

    A = np.asarray(payoff, dtype=float)

    n_rows, n_cols = A.shape

    # Initialize histories.
    row_history = [int(init_row)]
    col_history = [int(init_col)]

    # Initialize action counts.
    row_counts = np.zeros(n_rows, dtype=int)
    col_counts = np.zeros(n_cols, dtype=int)

    row_counts[init_row] += 1
    col_counts[init_col] += 1

    for _ in range(iterations):

        # Calculate averages BEFORE either player moves.
        row_avg = row_counts / np.sum(row_counts)
        col_avg = col_counts / np.sum(col_counts)

        # Both players respond to the opponent's previous average.
        next_row = best_response(A, col_avg, "row")
        next_col = best_response(A, row_avg, "col")

        # Append both actions simultaneously.
        row_history.append(next_row)
        col_history.append(next_col)

        row_counts[next_row] += 1
        col_counts[next_col] += 1

    return _make_result(
        A, row_counts, col_counts,
        row_history, col_history
    )


def smoothed_self_play(payoff, iterations, eta, seed,
                       init_row=0, init_col=0):
    """Run smoothed self-play using best responses and random replay."""

    A = np.asarray(payoff, dtype=float)

    n_rows, n_cols = A.shape

    rng = np.random.default_rng(seed)

    row_history = [int(init_row)]
    col_history = [int(init_col)]

    row_counts = np.zeros(n_rows, dtype=int)
    col_counts = np.zeros(n_cols, dtype=int)

    row_counts[init_row] += 1
    col_counts[init_col] += 1

    for _ in range(iterations):

        # Snapshot both averages before either player acts.
        row_avg = row_counts / np.sum(row_counts)
        col_avg = col_counts / np.sum(col_counts)

        # Row player decides first.
        if rng.random() < eta:
            next_row = best_response(A, col_avg, "row")
        else:
            k = rng.integers(len(row_history))
            next_row = row_history[k]

        # Column player decides second, using the SAME old averages.
        if rng.random() < eta:
            next_col = best_response(A, row_avg, "col")
        else:
            k = rng.integers(len(col_history))
            next_col = col_history[k]

        # Append both actions after both decisions.
        row_history.append(int(next_row))
        col_history.append(int(next_col))

        row_counts[next_row] += 1
        col_counts[next_col] += 1

    result = _make_result(
        A, row_counts, col_counts,
        row_history, col_history
    )

    # Calculate the strategies used in the NEXT iteration.
    row_avg = row_counts / np.sum(row_counts)
    col_avg = col_counts / np.sum(col_counts)

    row_best = best_response(A, col_avg, "row")
    col_best = best_response(A, row_avg, "col")

    row_behaviour = (
        eta * np.eye(n_rows)[row_best]
        + (1 - eta) * row_avg
    )

    col_behaviour = (
        eta * np.eye(n_cols)[col_best]
        + (1 - eta) * col_avg
    )

    _, _, behaviour_exploitability = _game_metrics(
        A, row_behaviour, col_behaviour
    )

    result["behaviour_exploitability"] = behaviour_exploitability

    return result
