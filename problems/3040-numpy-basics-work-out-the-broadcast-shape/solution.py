def broadcast_shape(a, b):
    """Return the broadcast shape of two shapes, or None."""

    max_dims = max(len(a), len(b))

    a = (1,) * (max_dims - len(a)) + a
    b = (1,) * (max_dims - len(b)) + b

    result = []

    for x, y in zip(a, b):
        if x == y:
            result.append(x)
        elif x == 1:
            result.append(y)
        elif y == 1:
            result.append(x)
        else:
            return None

    return tuple(result)


def broadcast_all(shapes):
    """Return the broadcast shape of a list of shapes, or None."""

    result = ()

    for shape in shapes:
        result = broadcast_shape(result, shape)

        if result is None:
            return None

    return result