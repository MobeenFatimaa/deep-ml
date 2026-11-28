from collections import defaultdict
import numpy as np


def agreement_rate(judgments):
    """(fraction of agreeing labeler pairs, number of pairs), ties left out."""
    by_comp = defaultdict(list)
    for comp_id, _labeler, choice in judgments:
        if choice is not None:
            by_comp[comp_id].append(choice)

    total_pairs = 0
    agreeing_pairs = 0

    for choices in by_comp.values():
        k = len(choices)
        if k < 2:
            continue
        total_pairs += k * (k - 1) // 2
        for i in range(k):
            for j in range(i + 1, k):
                if choices[i] == choices[j]:
                    agreeing_pairs += 1

    if total_pairs == 0:
        return (0.0, 0)

    rate = round(agreeing_pairs / total_pairs, 4)
    return (rate, total_pairs)


def labeler_groups(counts, n_groups=5):
    """Greedy assignment of labelers to groups with balanced training data."""
    if n_groups <= 0:
        raise ValueError("n_groups must be positive")

    # Sort by decreasing count (-count), then ascending labeler name
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    group_totals = [0] * n_groups
    assignments = {}

    for labeler, count in ordered:
        # Pick group index with smallest total so far (lowest index on ties)
        best_g = min(range(n_groups), key=lambda g: (group_totals[g], g))
        assignments[labeler] = best_g
        group_totals[best_g] += count

    return assignments


def _sigmoid(x):
    x = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x))


def train_linear_rm(features, pairs, steps=300, lr=0.5):
    """Linear reward r = features @ w fitted by gradient descent on the pairwise loss."""
    X = np.asarray(features, dtype=np.float64)
    _, d = X.shape
    w = np.zeros(d, dtype=np.float64)

    if not pairs or steps <= 0:
        return w

    pair_arr = np.asarray(pairs, dtype=np.int64)
    win_idx = pair_arr[:, 0]
    lose_idx = pair_arr[:, 1]
    diff_feats = X[win_idx] - X[lose_idx]  # (P, d), phi_win - phi_lose
    n_pairs = diff_feats.shape[0]

    for _ in range(steps):
        margins = diff_feats @ w  # r_win - r_lose, shape (P,)
        # L = mean(log(1 + exp(-margin)))
        # dL/d(margin) = -sigmoid(-margin) = -(1 - sigmoid(margin))
        grad_coeff = -_sigmoid(-margins) / n_pairs  # (P,)
        grad = diff_feats.T @ grad_coeff  # (d,)
        w = w - lr * grad

    return w


def _eval_accuracy(features, pairs, w):
    if not pairs:
        return 0.0
    X = np.asarray(features, dtype=np.float64)
    pair_arr = np.asarray(pairs, dtype=np.int64)
    rewards = X @ w
    wins = rewards[pair_arr[:, 0]] > rewards[pair_arr[:, 1]]
    return round(float(np.mean(wins)), 4)


def heldout_labeler_accuracy(features, comparisons, groups, held_out, steps=300, lr=0.5):
    """(validation accuracy on the training groups, accuracy on the held-out group)."""
    train_pairs = []
    in_group_valid_pairs = []
    held_out_valid_pairs = []

    for labeler, winner, loser, split in comparisons:
        g = groups[labeler]
        if split == "train":
            if g != held_out:
                train_pairs.append((winner, loser))
        elif split == "valid":
            if g == held_out:
                held_out_valid_pairs.append((winner, loser))
            else:
                in_group_valid_pairs.append((winner, loser))

    w = train_linear_rm(features, train_pairs, steps=steps, lr=lr)
    in_group_acc = _eval_accuracy(features, in_group_valid_pairs, w)
    held_out_acc = _eval_accuracy(features, held_out_valid_pairs, w)
    return (in_group_acc, held_out_acc)


def labeler_cross_validation(features, comparisons, n_groups=5, steps=300, lr=0.5):
    """Hold out each labeler group in turn."""
    counts = defaultdict(int)
    for labeler, _winner, _loser, split in comparisons:
        if split == "train":
            counts[labeler] += 1

    groups = labeler_groups(dict(counts), n_groups=n_groups)

    in_group_list = []
    held_out_list = []

    for g in range(n_groups):
        in_acc, ho_acc = heldout_labeler_accuracy(
            features, comparisons, groups, held_out=g, steps=steps, lr=lr
        )
        in_group_list.append(in_acc)
        held_out_list.append(ho_acc)

    mean_in = round(float(np.mean(in_group_list)), 4) if in_group_list else 0.0
    mean_ho = round(float(np.mean(held_out_list)), 4) if held_out_list else 0.0

    return {
        "in_group": in_group_list,
        "held_out": held_out_list,
        "mean_in_group": mean_in,
        "mean_held_out": mean_ho,
    }