def find_bad_nodes(n, run_round, group_size=None, infer=False):
    """Return the sorted ids of the faulty nodes, using the fixed halving strategy."""
    if n <= 0:
        return []

    faulty = set()

    if group_size is None:
        initial_groups = [list(range(n))]
    else:
        initial_groups = [
            list(range(start, min(start + group_size, n)))
            for start in range(0, n, group_size)
        ]

    # Each item in `to_test` is a dict:
    #   {"group": list[int], "deferred_right": list[int] | None}
    to_test = [{"group": g, "deferred_right": None} for g in initial_groups]

    def process_failed_group(group, next_round_items):
        s = len(group)
        if s == 1:
            faulty.add(group[0])
            return
        mid = (s + 1) // 2
        left = group[:mid]
        right = group[mid:]
        if not infer:
            next_round_items.append({"group": left, "deferred_right": None})
            next_round_items.append({"group": right, "deferred_right": None})
        else:
            next_round_items.append({"group": left, "deferred_right": right})

    while to_test:
        round_items = []
        deferred_items = []
        busy = set()

        for item in to_test:
            g = item["group"]
            if any(node in busy for node in g):
                deferred_items.append(item)
            else:
                round_items.append(item)
                busy.update(g)

        if not round_items:
            to_test = deferred_items
            continue

        results = run_round([item["group"] for item in round_items])
        next_round_items = []

        for item, passed in zip(round_items, results):
            g = item["group"]
            deferred_right = item["deferred_right"]

            if passed:
                if deferred_right is not None:
                    # Sibling inference: left passed => right must contain a faulty node.
                    process_failed_group(deferred_right, next_round_items)
            else:
                process_failed_group(g, next_round_items)
                if deferred_right is not None:
                    next_round_items.append({"group": deferred_right, "deferred_right": None})

        to_test = next_round_items + deferred_items

    return sorted(faulty)