import numpy as np


def _validate_split_and_passes(split, passes):
    if split is None or isinstance(split, (str, bytes)):
        raise ValueError("split must be a sequence of three non-negative integers")
    try:
        parts = list(split)
    except TypeError as exc:
        raise ValueError("split must be a sequence of three non-negative integers") from exc

    if len(parts) != 3:
        raise ValueError(f"split must have exactly three entries, got {len(parts)}")

    validated = []
    for p in parts:
        if isinstance(p, bool) or not isinstance(p, (int, np.integer)) or p < 0:
            raise ValueError(f"split entries must be non-negative integers, got {p}")
        validated.append(int(p))

    if isinstance(passes, bool) or not isinstance(passes, (int, np.integer)) or passes < 1:
        raise ValueError(f"passes must be an integer greater than or equal to 1, got {passes}")

    return tuple(validated), int(passes)


def apply_layer(x, layer):
    """One layer: x + tanh(x W + b) for x of shape (T, d)."""
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim != 2:
        raise ValueError(f"x must have shape (T, d), got 2D-incompatible ndim={x_arr.ndim}")

    _, d = x_arr.shape
    w_arr = np.asarray(layer["W"], dtype=float)
    b_arr = np.asarray(layer["b"], dtype=float)

    if w_arr.shape != (d, d):
        raise ValueError(f"W must have shape ({d}, {d}), got {w_arr.shape}")
    if b_arr.shape != (d,):
        raise ValueError(f"b must have shape ({d},), got {b_arr.shape}")

    return x_arr + np.tanh(x_arr @ w_arr + b_arr)


def application_order(split, passes):
    """Layer indices in application order for split = (n_prelude, n_middle, n_coda)."""
    (n_prelude, n_middle, n_coda), num_passes = _validate_split_and_passes(split, passes)

    prelude_indices = list(range(0, n_prelude))
    middle_indices = list(range(n_prelude, n_prelude + n_middle))
    coda_indices = list(range(n_prelude + n_middle, n_prelude + n_middle + n_coda))

    order = []
    order.extend(prelude_indices)
    for _ in range(num_passes):
        order.extend(middle_indices)
    order.extend(coda_indices)
    return order


def looped_forward(x, layers, split, passes):
    """Return (out, n_applications, n_stored) for the stack with a looped middle."""
    (n_prelude, n_middle, n_coda), num_passes = _validate_split_and_passes(split, passes)

    if len(layers) != n_prelude + n_middle + n_coda:
        raise ValueError(
            f"Sum of split ({n_prelude + n_middle + n_coda}) must equal len(layers) ({len(layers)})"
        )

    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim != 2:
        raise ValueError(f"x must have shape (T, d), got ndim={x_arr.ndim}")

    order = application_order((n_prelude, n_middle, n_coda), num_passes)
    current = np.array(x_arr, dtype=float, copy=True)

    for idx in order:
        current = apply_layer(current, layers[idx])

    return current, len(order), len(layers)