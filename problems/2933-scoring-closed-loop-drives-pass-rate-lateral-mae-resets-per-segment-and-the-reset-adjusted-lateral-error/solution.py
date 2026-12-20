from collections import defaultdict
import numpy as np

RESET_PENALTY_PER_SEGMENT = 3.0 / 26.0


def segment_mae(errors):
    """Mean absolute lateral error of one segment, rounded to 4 decimals."""
    arr = np.asarray(errors, dtype=float)
    if arr.size == 0:
        raise ValueError("errors must be non-empty.")
    return round(float(np.mean(np.abs(arr))), 4)


def reset_adjusted_error(lateral_mae, resets_per_segment):
    """Lateral MAE plus 3/26 m per average reset, rounded to 4 decimals."""
    if lateral_mae < 0 or resets_per_segment < 0:
        raise ValueError("lateral_mae and resets_per_segment must be non-negative.")
    adjusted = float(lateral_mae) + RESET_PENALTY_PER_SEGMENT * float(resets_per_segment)
    return round(adjusted, 4)


def _summarize_group(group):
    n = len(group)
    seg_maes = []
    passed_count = 0
    total_resets = 0

    for seg in group:
        errors = seg["lat_errors"]
        arr = np.asarray(errors, dtype=float)
        if arr.size == 0:
            raise ValueError("Each segment must have at least one lateral error.")

        resets = seg["resets"]
        if isinstance(resets, bool) or not isinstance(resets, (int, np.integer)) or resets < 0:
            raise ValueError("resets must be a non-negative whole number.")

        seg_maes.append(float(np.mean(np.abs(arr))))
        total_resets += int(resets)
        if bool(seg["passed"]):
            passed_count += 1

    pass_rate = passed_count / n
    lateral_mae = sum(seg_maes) / n
    resets_per_segment = total_resets / n
    reset_adjusted = lateral_mae + RESET_PENALTY_PER_SEGMENT * resets_per_segment

    return {
        "segments": n,
        "pass_rate": round(pass_rate, 4),
        "lateral_mae": round(lateral_mae, 4),
        "resets_per_segment": round(resets_per_segment, 4),
        "reset_adjusted": round(reset_adjusted, 4),
    }


def score_drives(segments):
    """Return {"overall": metrics, "by_type": {type: metrics}} with five metrics per group."""
    if not segments:
        raise ValueError("segments must be non-empty.")

    grouped = defaultdict(list)
    for seg in segments:
        grouped[seg["type"]].append(seg)

    overall = _summarize_group(segments)
    by_type = {kind: _summarize_group(grouped[kind]) for kind in sorted(grouped)}

    return {
        "overall": overall,
        "by_type": by_type,
    }