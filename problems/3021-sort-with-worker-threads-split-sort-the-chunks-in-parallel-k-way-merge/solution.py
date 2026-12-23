import heapq
import threading


def threaded_sort(items, num_threads, key=None):
    """Sort items with one thread per chunk; return {"sorted": list, "chunks": [(start, end), ...]}."""
    n = len(items)
    if n == 0:
        return {"sorted": [], "chunks": []}

    p = min(num_threads, n)
    base_size, remainder = divmod(n, p)

    chunks = []
    start = 0
    for i in range(p):
        size = base_size + (1 if i < remainder else 0)
        end = start + size
        chunks.append((start, end))
        start = end

    results = [None] * p
    errors = [None] * p
    key_fn = key if key is not None else (lambda x: x)

    def worker(chunk_idx, chunk_start, chunk_end):
        try:
            decorated = []
            for local_idx in range(chunk_start, chunk_end):
                item = items[local_idx]
                k_val = key_fn(item)
                decorated.append((k_val, local_idx - chunk_start, item))
            decorated.sort(key=lambda entry: (entry[0], entry[1]))
            results[chunk_idx] = [(entry[0], entry[2]) for entry in decorated]
        except BaseException as exc:
            errors[chunk_idx] = exc

    threads = [
        threading.Thread(target=worker, args=(i, s, e))
        for i, (s, e) in enumerate(chunks)
    ]

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for err in errors:
        if err is not None:
            raise err

    heap = []
    for chunk_idx, chunk_items in enumerate(results):
        if chunk_items:
            k_val, item = chunk_items[0]
            heapq.heappush(heap, (k_val, chunk_idx, 0, item))

    merged = []
    while heap:
        _, chunk_idx, pos, item = heapq.heappop(heap)
        merged.append(item)
        next_pos = pos + 1
        chunk_items = results[chunk_idx]
        if next_pos < len(chunk_items):
            next_k, next_item = chunk_items[next_pos]
            heapq.heappush(heap, (next_k, chunk_idx, next_pos, next_item))

    return {"sorted": merged, "chunks": chunks}