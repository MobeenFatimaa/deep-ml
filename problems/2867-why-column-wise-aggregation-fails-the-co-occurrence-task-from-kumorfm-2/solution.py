COLUMN_FEATURES = ("count", "sum_a", "sum_b", "mean_a", "mean_b", "max_a", "max_b")


def _compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    wins = 0.0
    for sp in pos_scores:
        for sn in neg_scores:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / (len(pos_scores) * len(neg_scores)), 4)


def expressivity_report(parents, children):
    """Labels, AUROC of seven column-wise features and of one row-level feature, and colliding pairs."""
    parent_list = list(parents)
    if len(set(parent_list)) != len(parent_list):
        raise ValueError("parents must contain distinct parent ids.")

    stats = {
        pid: {
            "count": 0,
            "sum_a": 0,
            "sum_b": 0,
            "max_a": 0,
            "max_b": 0,
            "row_ab": 0,
            "y": 0,
        }
        for pid in parent_list
    }

    for pid, a, b in children:
        if pid not in stats:
            continue
        rec = stats[pid]
        rec["count"] += 1
        rec["sum_a"] += a
        rec["sum_b"] += b
        if a > rec["max_a"]:
            rec["max_a"] = a
        if b > rec["max_b"]:
            rec["max_b"] = b
        if a == 1 and b == 1:
            rec["row_ab"] += 1
            rec["y"] = 1

    labels: list[int] = []
    col_vectors: dict[str, list[float]] = {name: [] for name in COLUMN_FEATURES}
    row_vector: list[float] = []
    col_tuples: list[tuple] = []

    for pid in parent_list:
        rec = stats[pid]
        cnt = rec["count"]
        mean_a = (rec["sum_a"] / cnt) if cnt > 0 else 0.0
        mean_b = (rec["sum_b"] / cnt) if cnt > 0 else 0.0

        feat_map = {
            "count": float(cnt),
            "sum_a": float(rec["sum_a"]),
            "sum_b": float(rec["sum_b"]),
            "mean_a": float(mean_a),
            "mean_b": float(mean_b),
            "max_a": float(rec["max_a"]),
            "max_b": float(rec["max_b"]),
        }

        labels.append(rec["y"])
        for name in COLUMN_FEATURES:
            col_vectors[name].append(feat_map[name])
        row_vector.append(float(rec["row_ab"]))
        col_tuples.append(tuple(feat_map[name] for name in COLUMN_FEATURES))

    pos_indices = [i for i, y in enumerate(labels) if y == 1]
    neg_indices = [i for i, y in enumerate(labels) if y == 0]

    if not pos_indices or not neg_indices:
        raise ValueError("All parents have the same label; AUROC requires both positive and negative parents.")

    auroc_column = {
        name: _compute_auroc(
            [col_vectors[name][i] for i in pos_indices],
            [col_vectors[name][j] for j in neg_indices],
        )
        for name in COLUMN_FEATURES
    }

    auroc_row = _compute_auroc(
        [row_vector[i] for i in pos_indices],
        [row_vector[j] for j in neg_indices],
    )

    colliding_pairs = sum(
        1 for i in pos_indices for j in neg_indices if col_tuples[i] == col_tuples[j]
    )
    pairs = len(pos_indices) * len(neg_indices)

    return {
        "labels": labels,
        "auroc_column": auroc_column,
        "auroc_row": auroc_row,
        "colliding_pairs": colliding_pairs,
        "pairs": pairs,
    }