
import numpy as np


def minimax_leaf(node, depth, maximizing, children, features, outcomes, w):
    """Return the minimax search value and its principal leaf."""

    weights = np.asarray(w, dtype=float)

    # Terminal positions have fixed outcomes.
    if node in outcomes:
        return float(outcomes[node]), node

    # Evaluate frontier positions using the static value function.
    if depth == 0 or not children.get(node):
        value = float(np.dot(weights, features[node]))
        return value, node

    child_nodes = children[node]

    # Search the first child initially to preserve first-child tie-breaking.
    best_value, best_leaf = minimax_leaf(
        child_nodes[0], depth - 1, not maximizing,
        children, features, outcomes, weights
    )

    for child in child_nodes[1:]:
        value, leaf = minimax_leaf(
            child, depth - 1, not maximizing,
            children, features, outcomes, weights
        )

        if maximizing:
            if value > best_value:
                best_value = value
                best_leaf = leaf
        else:
            if value < best_value:
                best_value = value
                best_leaf = leaf

    return float(best_value), best_leaf


def _treestrap_search(node, depth, maximizing,
                      children, features, outcomes, weights):
    """
    Return:
        search_value: minimax value of this node
        update_sum: sum of TreeStrap contributions in its subtree
    """

    # Terminal nodes have fixed values and no weight contribution.
    if node in outcomes:
        return float(outcomes[node]), np.zeros_like(weights)

    # Frontier nodes use their static values and contribute zero.
    if depth == 0 or not children.get(node):
        value = float(np.dot(weights, features[node]))
        return value, np.zeros_like(weights)

    # Search every child and accumulate its TreeStrap contribution.
    child_values = []
    subtree_sum = np.zeros_like(weights)

    for child in children[node]:
        value, child_sum = _treestrap_search(
            child, depth - 1, not maximizing,
            children, features, outcomes, weights
        )

        child_values.append(value)
        subtree_sum += child_sum

    # Determine this node's minimax value.
    if maximizing:
        node_value = max(child_values)
    else:
        node_value = min(child_values)

    # This node is expanded, so add its own TreeStrap contribution.
    static_value = float(np.dot(weights, features[node]))

    node_contribution = (
        node_value - static_value
    ) * features[node]

    subtree_sum += node_contribution

    return float(node_value), subtree_sum


def search_updates(s_t, s_next, depth, maximizing,
                   children, features, outcomes, w, alpha):
    """
    Return TD-Root, TD-Leaf, and TreeStrap weight changes.
    """

    if s_t in outcomes:
        raise ValueError("s_t must not be a terminal position.")

    weights = np.asarray(w, dtype=float)
    features = np.asarray(features, dtype=float)

    # Search the current position.
    v_t, leaf_t = minimax_leaf(
        s_t, depth, maximizing,
        children, features, outcomes, weights
    )

    # Search the next position with the other player moving.
    v_next, _ = minimax_leaf(
        s_next, depth, not maximizing,
        children, features, outcomes, weights
    )

    # Static value of the current root.
    static_root = float(np.dot(weights, features[s_t]))

    # TD-Root: update using the root features.
    td_root = (
        alpha * (v_next - static_root) * features[s_t]
    )

    # TD-Leaf: update using the principal leaf features.
    if leaf_t in outcomes:
        td_leaf = np.zeros_like(weights)
    else:
        td_leaf = (
            alpha * (v_next - v_t) * features[leaf_t]
        )

    # TreeStrap: sum contributions from all expanded nodes.
    _, tree_sum = _treestrap_search(
        s_t, depth, maximizing,
        children, features, outcomes, weights
    )

    treestrap = alpha * tree_sum

    return {
        "td_root": np.round(td_root, 4).tolist(),
        "td_leaf": np.round(td_leaf, 4).tolist(),
        "treestrap": np.round(treestrap, 4).tolist()
    }


def treestrap_train(positions, depth, children,
                    features, outcomes, w, alpha, sweeps):
    """
    Train weights using online TreeStrap updates.

    Return:
        final weights rounded to 4 decimals
        gap after the initial state and every sweep
    """

    features = np.asarray(features, dtype=float)

    # Copy weights so the input is never modified.
    weights = np.asarray(w, dtype=float).copy()

    def calculate_gap():
        if not positions:
            return 0.0

        total_gap = 0.0

        for node, maximizing in positions:
            search_value, _ = minimax_leaf(
                node, depth, maximizing,
                children, features, outcomes, weights
            )

            static_value = float(
                np.dot(weights, features[node])
            )

            total_gap += abs(search_value - static_value)

        return total_gap / len(positions)

    # Initial gap before training.
    gaps = [round(calculate_gap(), 4)]

    # Perform online training sweeps.
    for _ in range(sweeps):
        for node, maximizing in positions:

            if node in outcomes:
                raise ValueError(
                    "Training positions must not be terminal."
                )

            # Compute the TreeStrap update using current weights.
            _, tree_sum = _treestrap_search(
                node, depth, maximizing,
                children, features, outcomes, weights
            )

            # Update immediately before processing the next position.
            weights += alpha * tree_sum

        # Record the gap after this complete sweep.
        gaps.append(round(calculate_gap(), 4))

    return np.round(weights, 4).tolist(), gaps
