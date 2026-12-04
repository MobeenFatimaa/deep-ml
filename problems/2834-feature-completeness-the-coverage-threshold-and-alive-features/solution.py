import numpy as np


def alive_features(n_features, dead_fraction):
    """Return the number of alive features."""
    return float(n_features * (1.0 - dead_fraction))


def coverage_curve(freqs, covered, edges):
    """Return [(count, covered fraction or None)] per log10-frequency bin."""
    edges_arr = np.asarray(edges, dtype=float)
    if edges_arr.ndim != 1 or edges_arr.size < 2:
        return []

    freqs_arr = np.asarray(freqs, dtype=float)
    cov_arr = np.asarray(covered, dtype=bool)
    log_freqs = np.log10(freqs_arr)

    curve = []
    for b in range(edges_arr.size - 1):
        low, high = edges_arr[b], edges_arr[b + 1]
        mask = (log_freqs >= low) & (log_freqs < high)
        count = int(np.count_nonzero(mask))
        if count == 0:
            curve.append((0, None))
        else:
            frac = float(np.mean(cov_arr[mask]))
            curve.append((count, frac))

    return curve


def threshold_frequency(freqs, covered, edges):
    """Return the frequency where coverage first reaches one half, or None."""
    edges_arr = np.asarray(edges, dtype=float)
    curve = coverage_curve(freqs, covered, edges_arr)

    non_empty = []
    for b, (count, frac) in enumerate(curve):
        if count > 0 and frac is not None:
            centre = float(0.5 * (edges_arr[b] + edges_arr[b + 1]))
            non_empty.append((centre, frac))

    for idx, (c1, p1) in enumerate(non_empty):
        if p1 >= 0.5:
            if idx == 0:
                return float(10.0 ** c1)
            c0, p0 = non_empty[idx - 1]
            if p1 == p0:
                return float(10.0 ** c1)
            log_thresh = c0 + ((0.5 - p0) / (p1 - p0)) * (c1 - c0)
            return float(10.0 ** log_thresh)

    return None


def compare_runs(runs, edges):
    """Return [(alive features, threshold, threshold * alive)] per run."""
    results = []
    for run in runs:
        alive = alive_features(run["n_features"], run["dead_fraction"])
        thresh = threshold_frequency(run["freqs"], run["covered"], edges)
        scaled = None if thresh is None else float(thresh * alive)
        results.append((alive, thresh, scaled))
    return results