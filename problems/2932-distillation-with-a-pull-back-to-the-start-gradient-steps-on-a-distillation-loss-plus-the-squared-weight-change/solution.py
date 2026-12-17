import numpy as np


def _validate_shapes(W, W0, X, teacher):
    W_arr = np.asarray(W, dtype=float)
    W0_arr = np.asarray(W0, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    Y_arr = np.asarray(teacher, dtype=float)

    if (
        W_arr.ndim != 2
        or W0_arr.ndim != 2
        or X_arr.ndim != 2
        or Y_arr.ndim != 2
    ):
        raise ValueError("W, W0, X, and teacher must all be 2-D arrays.")

    N, d = X_arr.shape
    d_w, k = W_arr.shape
    if N == 0 or d == 0 or k == 0:
        raise ValueError("Arrays must have non-zero dimensions.")
    if W0_arr.shape != (d, k):
        raise ValueError("W0 must have the same shape (d, k) as W.")
    if d_w != d:
        raise ValueError("X second dimension d must match W first dimension d.")
    if Y_arr.shape != (N, k):
        raise ValueError("teacher must have shape (N, k).")

    return W_arr, W0_arr, X_arr, Y_arr


def pass_loss(W, W0, X, teacher, lam=1.0):
    """Return (kd, penalty, total): MSE to the teacher, lam * ||W - W0||^2, and their sum, rounded to 6 decimals."""
    W_arr, W0_arr, X_arr, Y_arr = _validate_shapes(W, W0, X, teacher)
    lam_val = float(lam)

    err = X_arr @ W_arr - Y_arr
    kd = float(np.mean(err ** 2))
    penalty = float(lam_val * np.sum((W_arr - W0_arr) ** 2))
    total = kd + penalty

    return (round(kd, 6), round(penalty, 6), round(total, 6))


def pass_gradient(W, W0, X, teacher, lam=1.0):
    """Return the gradient of the pass loss with respect to W, shape (d, k)."""
    W_arr, W0_arr, X_arr, Y_arr = _validate_shapes(W, W0, X, teacher)
    lam_val = float(lam)

    N, d = X_arr.shape
    _, k = W_arr.shape
    err = X_arr @ W_arr - Y_arr

    grad_kd = (2.0 / (N * k)) * (X_arr.T @ err)
    grad_pen = 2.0 * lam_val * (W_arr - W0_arr)
    return grad_kd + grad_pen


def distill_pass(W0, X, teacher, lr, steps, lam=1.0):
    """Gradient descent from W0; return (W, history) with steps + 1 entries of pass_loss."""
    _, W0_arr, X_arr, Y_arr = _validate_shapes(W0, W0, X, teacher)

    lr_val = float(lr)
    lam_val = float(lam)

    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer, float)):
        raise ValueError("steps must be a non-negative whole number.")
    if isinstance(steps, float) and not steps.is_integer():
        raise ValueError("steps must be a whole number.")
    n_steps = int(steps)

    if not (lr_val > 0.0) or not (lam_val >= 0.0) or n_steps < 0:
        raise ValueError("Require lr > 0, lam >= 0, and steps >= 0.")

    W = W0_arr.copy()
    history = [pass_loss(W, W0_arr, X_arr, Y_arr, lam_val)]

    for _ in range(n_steps):
        grad = pass_gradient(W, W0_arr, X_arr, Y_arr, lam_val)
        W = W - lr_val * grad
        history.append(pass_loss(W, W0_arr, X_arr, Y_arr, lam_val))

    return W, history