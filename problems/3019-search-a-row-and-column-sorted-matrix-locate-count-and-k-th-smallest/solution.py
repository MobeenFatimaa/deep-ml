def _matrix_shape(matrix):
    if not matrix or not matrix[0]:
        return 0, 0
    return len(matrix), len(matrix[0])


def locate(matrix, target):
    """Return (row, col) of target (topmost row, then rightmost), or None."""
    n, m = _matrix_shape(matrix)
    if n == 0 or m == 0:
        return None

    r, c = 0, m - 1
    while r < n and c >= 0:
        val = matrix[r][c]
        if val == target:
            return (r, c)
        if val > target:
            c -= 1
        else:
            r += 1
    return None


def count_at_most(matrix, x):
    """Return the number of entries that are <= x."""
    n, m = _matrix_shape(matrix)
    if n == 0 or m == 0:
        return 0

    total = 0
    r, c = 0, m - 1
    while r < n and c >= 0:
        if matrix[r][c] <= x:
            total += c + 1
            r += 1
        else:
            c -= 1
    return total


def kth_smallest(matrix, k):
    """Return the k-th smallest entry (1-indexed), or None if k is out of range."""
    n, m = _matrix_shape(matrix)
    total_entries = n * m
    if total_entries == 0 or k < 1 or k > total_entries:
        return None

    lo = matrix[0][0]
    hi = matrix[n - 1][m - 1]

    while lo < hi:
        mid = lo + (hi - lo) // 2
        if count_at_most(matrix, mid) >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo