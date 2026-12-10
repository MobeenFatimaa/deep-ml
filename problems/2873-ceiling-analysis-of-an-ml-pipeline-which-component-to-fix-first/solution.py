def _validate_and_index_runs(components, runs, require_all_prefixes: bool = True):
    comp_list = list(components)
    if not comp_list:
        raise ValueError("components must not be empty.")

    comp_set = set(comp_list)
    if len(comp_set) != len(comp_list):
        raise ValueError("components must not contain repeated names.")

    runs_by_key: dict[frozenset[str], float] = {}
    for run in runs:
        if not isinstance(run, (list, tuple)) or len(run) != 2:
            raise ValueError("Each run must be a (perfect, accuracy) pair.")
        perfect, acc = run

        if isinstance(acc, bool) or not isinstance(acc, (int, float)) or not (0.0 <= float(acc) <= 1.0):
            raise ValueError("Each run's accuracy must be a number in [0, 1].")

        perfect_list = list(perfect)
        for name in perfect_list:
            if name not in comp_set:
                raise ValueError(f"Unknown component '{name}' in run.")

        key = frozenset(perfect_list)
        if key in runs_by_key:
            raise ValueError("Duplicate runs with the same set of perfect components are not allowed.")

        runs_by_key[key] = round(float(acc), 4)

    baseline_key = frozenset()
    if baseline_key not in runs_by_key:
        raise ValueError("Missing baseline run with empty perfect list.")

    if require_all_prefixes:
        for i in range(len(comp_list) + 1):
            prefix_key = frozenset(comp_list[:i])
            if prefix_key not in runs_by_key:
                raise ValueError(f"Missing required prefix run for components {comp_list[:i]}.")

    return comp_list, runs_by_key


def cumulative_accuracies(components, runs):
    """[baseline, first perfect, first two perfect, ..., all perfect], each rounded to 4 decimals."""
    comp_list, runs_by_key = _validate_and_index_runs(components, runs, require_all_prefixes=True)
    return [runs_by_key[frozenset(comp_list[:i])] for i in range(len(comp_list) + 1)]


def ceiling_analysis(components, runs, min_gain=0.005):
    """Per-component gains from the cumulative runs, a ranking, what to fix first, and the components with no gain."""
    comp_list = list(components)
    acc = cumulative_accuracies(comp_list, runs)

    gains = [round(acc[i + 1] - acc[i], 4) for i in range(len(comp_list))]

    # Pipeline order is preserved so Python's Timsort breaks ties in favor of earlier components.
    ranked_pairs = sorted(zip(comp_list, gains), key=lambda pair: -pair[1])
    ranking = [name for name, _ in ranked_pairs]

    top_gain = ranked_pairs[0][1]
    fix_first = ranked_pairs[0][0] if top_gain > min_gain else None

    no_gain = [name for name, gain in zip(comp_list, gains) if gain <= min_gain]
    headroom = round(acc[-1] - acc[0], 4)

    return {
        "gains": gains,
        "ranking": ranking,
        "fix_first": fix_first,
        "no_gain": no_gain,
        "headroom": headroom,
    }


def isolated_gains(components, runs):
    """Gain over the baseline of each run with exactly one perfect component."""
    comp_list, runs_by_key = _validate_and_index_runs(components, runs, require_all_prefixes=False)
    baseline = runs_by_key[frozenset()]

    result: dict[str, float] = {}
    for name in comp_list:
        single_key = frozenset([name])
        if single_key in runs_by_key:
            result[name] = round(runs_by_key[single_key] - baseline, 4)

    return result