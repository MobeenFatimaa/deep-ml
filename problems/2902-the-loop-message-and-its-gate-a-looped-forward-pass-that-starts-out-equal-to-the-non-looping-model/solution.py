import numpy as np


def _apply_single_layer(x, layer):
    w = np.asarray(layer["W"], dtype=float)
    b = np.asarray(layer["b"], dtype=float)
    return x + np.tanh(x @ w + b)


def run_layers(x, layers):
    """Apply each layer x + tanh(x W + b) in order; x has shape (T, d)."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"x must have shape (T, d), got ndim={arr.ndim}")

    _, d = arr.shape
    out = np.array(arr, dtype=float, copy=True)

    for layer in layers:
        w = np.asarray(layer["W"], dtype=float)
        b = np.asarray(layer["b"], dtype=float)
        if w.shape != (d, d):
            raise ValueError(f"W must have shape ({d}, {d}), got {w.shape}")
        if b.shape != (d,):
            raise ValueError(f"b must have shape ({d},), got {b.shape}")
        out = _apply_single_layer(out, layer)

    return out


def message_loop_forward(x, prelude, middle, coda, alpha, passes):
    """Return (y, deltas) for the looped forward pass with a gated message."""
    if isinstance(passes, bool) or not isinstance(passes, (int, np.integer)) or passes < 1:
        raise ValueError(f"passes must be an integer >= 1, got {passes}")

    num_passes = int(passes)
    alpha_val = float(alpha)

    p = run_layers(x, prelude)
    g = float(np.tanh(alpha_val))

    m_prev = run_layers(p, middle)
    deltas = []

    for _ in range(2, num_passes + 1):
        m_curr = run_layers(p + g * m_prev, middle)
        diff = m_curr - m_prev
        deltas.append(float(np.sqrt(np.sum(diff * diff))))
        m_prev = m_curr

    y = run_layers(m_prev, coda)
    return y, deltas


def _loss(x, prelude, middle, coda, target, passes, alpha):
    y, _ = message_loop_forward(x, prelude, middle, coda, alpha, passes)
    target_arr = np.asarray(target, dtype=float)
    if target_arr.shape != y.shape:
        raise ValueError(f"target shape {target_arr.shape} must match y shape {y.shape}")
    diff = y - target_arr
    return 0.5 * float(np.sum(diff * diff))


def gate_gradient(x, prelude, middle, coda, target, passes, alpha=0.0, eps=1e-4):
    """Centred finite difference of the loss 0.5 * sum((y - target)**2) with respect to alpha."""
    if isinstance(passes, bool) or not isinstance(passes, (int, np.integer)) or passes < 1:
        raise ValueError(f"passes must be an integer >= 1, got {passes}")
    if eps <= 0.0 or not np.isfinite(eps):
        raise ValueError(f"eps must be positive and finite, got {eps}")

    alpha_val = float(alpha)
    eps_val = float(eps)

    loss_plus = _loss(x, prelude, middle, coda, target, passes, alpha_val + eps_val)
    loss_minus = _loss(x, prelude, middle, coda, target, passes, alpha_val - eps_val)
    return float((loss_plus - loss_minus) / (2.0 * eps_val))