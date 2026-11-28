import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def huber(r, delta):
    """Huber loss, elementwise."""
    is_scalar = np.isscalar(r)
    r_arr = np.asarray(r, dtype=np.float64)
    delta = float(delta)

    abs_r = np.abs(r_arr)
    quad_mask = abs_r <= delta

    out = np.empty_like(r_arr, dtype=np.float64)
    out[quad_mask] = 0.5 * (r_arr[quad_mask] ** 2)
    out[~quad_mask] = delta * (abs_r[~quad_mask] - 0.5 * delta)

    if is_scalar:
        return float(out.item())
    return out


def _huber_grad_wrt_r(r, delta):
    """Derivative d(Huber_delta(r)) / dr."""
    abs_r = np.abs(r)
    delta = float(delta)
    return np.where(abs_r <= delta, r, delta * np.sign(r))


def _lse_and_grad(params, N, D):
    """Compute LSE(a - alpha*log(N), b - beta*log(D), e) and gradients wrt params."""
    a, b, e, alpha, beta = [float(x) for x in params]
    N_arr = np.asarray(N, dtype=np.float64)
    D_arr = np.asarray(D, dtype=np.float64)

    log_N = np.log(N_arr)
    log_D = np.log(D_arr)

    x1 = a - alpha * log_N
    x2 = b - beta * log_D
    x3 = np.full_like(log_N, e, dtype=np.float64)

    X = np.stack([x1, x2, x3], axis=0)  # (3, m)
    lse = logsumexp(X, axis=0)         # (m,)

    # Softmax weights w_k = exp(x_k - lse)
    w = np.exp(X - lse[None, :])        # (3, m)
    w1, w2, w3 = w[0], w[1], w[2]

    # Partial derivatives of lse wrt (a, b, e, alpha, beta) for each sample i
    dlse_da = w1
    dlse_db = w2
    dlse_de = w3
    dlse_dalpha = -w1 * log_N
    dlse_dbeta = -w2 * log_D

    return lse, (dlse_da, dlse_db, dlse_de, dlse_dalpha, dlse_dbeta)


def parametric_objective(params, N, D, L, delta=1e-3):
    """Sum of Huber losses between LSE-predicted and observed log losses."""
    L_arr = np.asarray(L, dtype=np.float64)
    lse, _ = _lse_and_grad(params, N, D)
    residuals = lse - np.log(L_arr)
    return float(np.sum(huber(residuals, delta)))


def _objective_and_grad(params, N, D, L, delta=1e-3):
    """Return objective value and exact gradient vector of shape (5,)."""
    L_arr = np.asarray(L, dtype=np.float64)
    lse, (dlse_da, dlse_db, dlse_de, dlse_dalpha, dlse_dbeta) = _lse_and_grad(params, N, D)

    residuals = lse - np.log(L_arr)
    loss_val = float(np.sum(huber(residuals, delta)))
    dloss_dres = _huber_grad_wrt_r(residuals, delta)

    grad = np.array([
        np.sum(dloss_dres * dlse_da),
        np.sum(dloss_dres * dlse_db),
        np.sum(dloss_dres * dlse_de),
        np.sum(dloss_dres * dlse_dalpha),
        np.sum(dloss_dres * dlse_dbeta),
    ], dtype=np.float64)

    return loss_val, grad


def _default_grid():
    alphas = np.arange(0.0, 2.0 + 1e-9, 0.5)
    betas = np.arange(0.0, 2.0 + 1e-9, 0.5)
    es = np.arange(-1.0, 1.0 + 1e-9, 0.5)
    abs_grid = np.arange(0.0, 25.0 + 1e-9, 5.0)

    return [
        (float(a), float(b), float(e), float(alpha), float(beta))
        for alpha in alphas
        for beta in betas
        for e in es
        for a in abs_grid
        for b in abs_grid
    ]


def fit_parametric_loss(N, D, L, delta=1e-3, grid=None):
    """Fit E, A, B, alpha, beta by L-BFGS from a grid of starts; return the constants and frontier exponents."""
    N_arr = np.asarray(N, dtype=np.float64)
    D_arr = np.asarray(D, dtype=np.float64)
    L_arr = np.asarray(L, dtype=np.float64)

    starts = _default_grid() if grid is None else grid

    best_obj = np.inf
    best_params = None

    opts = {
        "ftol": 1e-15,
        "gtol": 1e-12,
        "maxiter": 2000,
    }

    for x0 in starts:
        res = minimize(
            _objective_and_grad,
            x0=np.asarray(x0, dtype=np.float64),
            args=(N_arr, D_arr, L_arr, float(delta)),
            method="L-BFGS-B",
            jac=True,
            options=opts,
        )
        if res.fun < best_obj:
            best_obj = float(res.fun)
            best_params = res.x

    a_opt, b_opt, e_opt, alpha_opt, beta_opt = [float(v) for v in best_params]
    denom = alpha_opt + beta_opt

    return {
        "E": float(np.exp(e_opt)),
        "A": float(np.exp(a_opt)),
        "B": float(np.exp(b_opt)),
        "alpha": alpha_opt,
        "beta": beta_opt,
        "a": float(beta_opt / denom) if denom != 0.0 else 0.0,
        "b": float(alpha_opt / denom) if denom != 0.0 else 0.0,
        "objective": float(best_obj),
    }