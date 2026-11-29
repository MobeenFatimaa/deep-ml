def replace_pair(
    sequences: list[list[int]], pair: tuple[int, int], new_id: int
) -> list[list[int]]:
    a, b = pair
    updated: list[list[int]] = []

    for seq in sequences:
        n = len(seq)
        if n < 2:
            updated.append(list(seq))
            continue

        merged: list[int] = []
        i = 0
        while i < n:
            if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                merged.append(new_id)
                i += 2
            else:
                merged.append(seq[i])
                i += 1
        updated.append(merged)

    return updated