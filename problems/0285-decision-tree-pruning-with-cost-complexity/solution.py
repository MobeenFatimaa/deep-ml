def compute_pruning_alphas(tree: dict) -> list:
    """
    Computes effective alpha values for cost-complexity pruning.

    Args:
        tree: Dictionary representing a decision tree node with keys:
            - 'samples': number of samples reaching this node
            - 'errors': misclassification count if node becomes a leaf
            - 'left': left child subtree (dict) or None
            - 'right': right child subtree (dict) or None

    Returns:
        List of effective alpha values for internal nodes, sorted ascending.
    """
    if not tree:
        return []

    alphas: list[float] = []

    def dfs(node: dict) -> tuple[float, int]:
        left = node.get("left")
        right = node.get("right")

        if left is None and right is None:
            return float(node["errors"]), 1

        subtree_errors = 0.0
        subtree_leaves = 0

        if left is not None:
            l_err, l_leaves = dfs(left)
            subtree_errors += l_err
            subtree_leaves += l_leaves

        if right is not None:
            r_err, r_leaves = dfs(right)
            subtree_errors += r_err
            subtree_leaves += r_leaves

        if subtree_leaves > 1:
            r_node = float(node["errors"])
            alpha = (r_node - subtree_errors) / (subtree_leaves - 1)
            alphas.append(alpha)

        return subtree_errors, subtree_leaves

    dfs(tree)
    return sorted(alphas)