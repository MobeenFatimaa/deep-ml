def bpe_encode(
    text: str, token_to_id: dict[str, int], merges: dict[tuple[int, int], int]
) -> list[int]:
    if not text:
        return []

    ids: list[int] = [token_to_id[ch] for ch in text]

    while len(ids) >= 2:
        best_pair: tuple[int, int] | None = None
        best_new_id: int | None = None

        for i in range(len(ids) - 1):
            pair = (ids[i], ids[i + 1])
            new_id = merges.get(pair)
            if new_id is not None and (best_new_id is None or new_id < best_new_id):
                best_new_id = new_id
                best_pair = pair

        if best_pair is None or best_new_id is None:
            break

        a, b = best_pair
        merged: list[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                merged.append(best_new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1

        ids = merged

    return ids