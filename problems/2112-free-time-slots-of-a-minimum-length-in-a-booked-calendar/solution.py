def free_slots(booked, window, duration):
    """Return the free [start, end] intervals in the window that last at least duration."""
    lo, hi = window
    if lo >= hi or duration <= 0:
        return []

    clipped = []
    for s, e in booked:
        cs = max(s, lo)
        ce = min(e, hi)
        if cs < ce:
            clipped.append((cs, ce))

    clipped.sort()

    merged = []
    for s, e in clipped:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            if e > merged[-1][1]:
                merged[-1][1] = e

    free = []
    cursor = lo
    for s, e in merged:
        if s - cursor >= duration:
            free.append([cursor, s])
        cursor = max(cursor, e)

    if hi - cursor >= duration:
        free.append([cursor, hi])

    return free