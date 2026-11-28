from collections import defaultdict, deque


def _norm_tile(tile):
    return tuple(int(x) for x in tile)


def smallest_tiling_rows(N, tiles, t_fin):
    """Return the smallest number of rows of a solution, or None when there is none."""
    if N < 0:
        return None

    width = 1 << N
    norm_tiles = [_norm_tile(t) for t in tiles]
    target_fin = _norm_tile(t_fin)

    unique_tiles = list(dict.fromkeys(norm_tiles))
    tile_set = set(unique_tiles)

    if target_fin not in tile_set or target_fin[1] != 0 or target_fin[2] != 0:
        return None

    by_left = defaultdict(list)
    for tile in unique_tiles:
        by_left[tile[0]].append(tile)

    all_rows = []
    current = [None] * width

    def build_rows(col, req_left):
        if col == width:
            all_rows.append(tuple(current))
            return
        is_last = (col == width - 1)
        for tile in by_left.get(req_left, ()):
            if is_last and tile[2] != 0:
                continue
            current[col] = tile
            build_rows(col + 1, tile[2])

    build_rows(0, 0)

    if not all_rows:
        return None

    bottom_rows = [r for r in all_rows if all(t[3] == 0 for t in r)]
    if not bottom_rows:
        return None

    top_rows = {
        r for r in all_rows
        if all(t[1] == 0 for t in r) and r[-1] == target_fin
    }
    if not top_rows:
        return None

    rows_by_downs = defaultdict(list)
    for r in all_rows:
        downs = tuple(t[3] for t in r)
        rows_by_downs[downs].append(r)

    queue = deque()
    visited = set()

    for r in bottom_rows:
        if r in top_rows:
            return 1
        visited.add(r)
        queue.append((r, 1))

    while queue:
        row, depth = queue.popleft()
        req_downs = tuple(t[1] for t in row)
        next_depth = depth + 1

        for nxt in rows_by_downs.get(req_downs, ()):
            if nxt in top_rows:
                return next_depth
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, next_depth))

    return None