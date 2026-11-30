import numpy as np


def _poly_mul(a, b):
    """Multiply two polynomials represented as sequences of coefficients from degree 0 upward."""
    res = np.zeros(len(a) + len(b) - 1, dtype=float)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            res[i + j] += ai * bj
    return res


def arima_forecast(y, p, d, q, h, m=10):
    """Fit ARIMA(p, d, q) by Hannan-Rissanen and return the forecast with 95% intervals."""
    y_arr = np.asarray(y, dtype=float)

    # 1. Difference
    w = np.diff(y_arr, n=d) if d > 0 else y_arr.copy()
    n = len(w)

    # 2. Long AR (only if q > 0)
    e_hat = np.zeros(n, dtype=float)
    if q > 0:
        idx_t = np.arange(m, n)
        X_ar = np.column_stack(
            [np.ones(len(idx_t), dtype=float)]
            + [w[idx_t - lag] for lag in range(1, m + 1)]
        )
        beta_ar, _, _, _ = np.linalg.lstsq(X_ar, w[idx_t], rcond=None)
        e_hat[idx_t] = w[idx_t] - X_ar @ beta_ar

    # 3. ARMA regression
    s = max(p, m + q) if q > 0 else p
    idx_arma = np.arange(s, n)
    cols = [np.ones(len(idx_arma), dtype=float)]
    for lag in range(1, p + 1):
        cols.append(w[idx_arma - lag])
    for lag in range(1, q + 1):
        cols.append(e_hat[idx_arma - lag])

    X_arma = np.column_stack(cols)
    coef, _, _, _ = np.linalg.lstsq(X_arma, w[idx_arma], rcond=None)

    c = float(coef[0])
    phi = [float(v) for v in coef[1 : 1 + p]]
    theta = [float(v) for v in coef[1 + p : 1 + p + q]]

    # 4. Residuals and sigma2
    e = np.zeros(n, dtype=float)
    for t in range(p, n):
        ar_sum = sum(phi[i] * w[t - (i + 1)] for i in range(p))
        ma_sum = sum(
            theta[j] * (e[t - (j + 1)] if t - (j + 1) >= 0 else 0.0)
            for j in range(q)
        )
        e[t] = w[t] - c - ar_sum - ma_sum

    dof = n - p - (1 + p + q)
    sigma2 = float(np.sum(e[p:] ** 2) / dof)

    # 5. Forecast on differenced scale, then invert differencing
    w_ext = list(w)
    e_ext = list(e) + [0.0] * h
    w_fc = []

    for k in range(1, h + 1):
        t = n - 1 + k
        ar_sum = sum(phi[i] * w_ext[t - (i + 1)] for i in range(p))
        ma_sum = sum(theta[j] * e_ext[t - (j + 1)] for j in range(q))
        w_pred = float(c + ar_sum + ma_sum)
        w_fc.append(w_pred)
        w_ext.append(w_pred)

    fc_arr = np.asarray(w_fc, dtype=float)
    if d > 0:
        # Reconstruct intermediate differenced series backwards to original scale
        diffs_tail = [np.diff(y_arr, n=k)[-1] for k in range(d - 1, -1, -1)]
        curr = fc_arr
        for anchor in diffs_tail:
            curr = anchor + np.cumsum(curr)
        forecast_vals = curr
    else:
        forecast_vals = fc_arr

    # 6. Psi-weights and 95% prediction intervals
    ar_poly = np.array([1.0] + [-v for v in phi], dtype=float)
    diff_poly = np.array([1.0], dtype=float)
    for _ in range(d):
        diff_poly = _poly_mul(diff_poly, np.array([1.0, -1.0], dtype=float))

    phi_star_poly = _poly_mul(ar_poly, diff_poly)
    phi_star = np.zeros(h + 1, dtype=float)
    max_deg = min(h, len(phi_star_poly) - 1)
    for i in range(1, max_deg + 1):
        phi_star[i] = -phi_star_poly[i]

    psi = np.zeros(h, dtype=float)
    psi[0] = 1.0
    for j in range(1, h):
        th_j = theta[j - 1] if j <= q else 0.0
        star_sum = sum(phi_star[i] * psi[j - i] for i in range(1, j + 1))
        psi[j] = th_j + star_sum

    cum_psi2 = np.cumsum(psi ** 2)
    half_widths = 1.96 * np.sqrt(sigma2 * cum_psi2)

    lower_vals = forecast_vals - half_widths
    upper_vals = forecast_vals + half_widths

    return {
        "c": c,
        "phi": phi,
        "theta": theta,
        "sigma2": sigma2,
        "forecast": [float(v) for v in forecast_vals],
        "lower": [float(v) for v in lower_vals],
        "upper": [float(v) for v in upper_vals],
    }