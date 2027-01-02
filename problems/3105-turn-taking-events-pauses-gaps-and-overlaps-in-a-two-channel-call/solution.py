def speech_units(flags, max_silent):
    """Return the (start, end) units of one speaker, bridging silences of up to max_silent frames."""
    units = []
    n = len(flags)
    start = None
    last_active = None

    for i in range(n):
        if flags[i]:
            if start is None:
                start = i
            last_active = i

        elif start is not None:
            if i - last_active > max_silent:
                units.append((start, last_active + 1))
                start = None
                last_active = None

    if start is not None:
        units.append((start, last_active + 1))

    return units


def turn_events(a, b, max_silent):
    """Return the (name, start, end) events of a two-channel recording in order of time."""
    n = len(a)

    # Bridge short silences first
    units_a = speech_units(a, max_silent)
    units_b = speech_units(b, max_silent)

    active_a = [False] * n
    active_b = [False] * n

    for start, end in units_a:
        for i in range(start, end):
            active_a[i] = True

    for start, end in units_b:
        for i in range(start, end):
            active_b[i] = True

    events = []
    i = 0

    while i < n:
        if active_a[i] and active_b[i]:
            start = i
            while i < n and active_a[i] and active_b[i]:
                i += 1
            events.append(("overlap", start, i))

        elif not active_a[i] and not active_b[i]:
            start = i
            while i < n and not active_a[i] and not active_b[i]:
                i += 1

            end = i

            # Ignore silence at recording boundaries
            if start > 0 and end < n:
                if active_a[start - 1] or active_b[start - 1] or \
                   active_a[end] or active_b[end]:
                    before = (active_a[start - 1], active_b[start - 1])
                    after = (active_a[end], active_b[end])

                    # Same speaker continues: pause
                    if (before[0] and after[0]) or (before[1] and after[1]):
                        events.append(("pause", start, end))
                    else:
                        events.append(("gap", start, end))

        else:
            i += 1

    return sorted(events, key=lambda x: (x[1], x[2]))


def seconds_per_minute(events, n_frames, frame_s):
    """Return the seconds of pause, gap and overlap per minute of recording."""
    totals = {
        "pause": 0,
        "gap": 0,
        "overlap": 0
    }

    for name, start, end in events:
        totals[name] += end - start

    duration = n_frames * frame_s

    return {
        name: round((frames * frame_s / duration) * 60, 4)
        for name, frames in totals.items()
    }