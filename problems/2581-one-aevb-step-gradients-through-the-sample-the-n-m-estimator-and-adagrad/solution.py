import numpy as np


def _sigmoid(x):
    x = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x))


def aevb_step(params, G, X, eps, N, lr):
    """One AEVB minibatch step: objective, bound, gradients, Adagrad-updated parameters and accumulators."""
    W3 = np.asarray(params["W3"], dtype=np.float64)
    b3 = np.asarray(params["b3"], dtype=np.float64)
    W4 = np.asarray(params["W4"], dtype=np.float64)
    b4 = np.asarray(params["b4"], dtype=np.float64)
    W5 = np.asarray(params["W5"], dtype=np.float64)
    b5 = np.asarray(params["b5"], dtype=np.float64)
    W1 = np.asarray(params["W1"], dtype=np.float64)
    b1 = np.asarray(params["b1"], dtype=np.float64)
    W2 = np.asarray(params["W2"], dtype=np.float64)
    b2 = np.asarray(params["b2"], dtype=np.float64)

    X = np.asarray(X, dtype=np.float64)       # (M, D)
    eps = np.asarray(eps, dtype=np.float64)   # (L, M, J)
    N = float(N)
    lr = float(lr)

    M, D = X.shape
    L, _, J = eps.shape
    scale = N / M

    # --- Forward Pass: Encoder ---
    a3 = X @ W3.T + b3                      # (M, H)
    h = np.tanh(a3)                         # (M, H)
    mu = h @ W4.T + b4                      # (M, J)
    log_var = h @ W5.T + b5                 # (M, J)
    sigma = np.exp(0.5 * log_var)           # (M, J)
    var = sigma ** 2                        # (M, J)

    # --- Reparameterization ---
    z = mu[None, :, :] + sigma[None, :, :] * eps  # (L, M, J)

    # --- Forward Pass: Decoder ---
    a1 = z @ W1.T + b1                      # (L, M, K)
    h1 = np.tanh(a1)                        # (L, M, K)
    a2 = h1 @ W2.T + b2                     # (L, M, D)
    y = _sigmoid(a2)                        # (L, M, D)

    # Safe log probabilities for reconstruction term
    eps_clip = 1e-12
    y_safe = np.clip(y, eps_clip, 1.0 - eps_clip)
    log_px_given_z = np.sum(
        X[None, :, :] * np.log(y_safe) + (1.0 - X[None, :, :]) * np.log(1.0 - y_safe),
        axis=-1,
    )  # (L, M)

    # Per-datapoint ELBO estimate L_tilde(x^(i))
    kl_per_dp = 0.5 * np.sum(1.0 + log_var - mu ** 2 - var, axis=-1)  # (M,)
    recon_per_dp = np.mean(log_px_given_z, axis=0)                   # (M,)
    elbo_per_dp = kl_per_dp + recon_per_dp                             # (M,)

    bound = float(np.mean(elbo_per_dp))

    # Prior log-density term (up to constant): -0.5 * sum(w^2)
    prior_term = 0.0
    for arr in (W3, b3, W4, b4, W5, b5, W1, b1, W2, b2):
        prior_term += 0.5 * float(np.sum(arr ** 2))

    objective = float(scale * np.sum(elbo_per_dp) - prior_term)

    # --- Backward Pass: dF / d(param) ---
    # d(log p(x|z)) / da2 = x - y
    dF_da2 = (scale / L) * (X[None, :, :] - y)              # (L, M, D)
    g_b2 = np.sum(dF_da2, axis=(0, 1))                      # (D,)
    g_W2 = np.einsum("lmd,lmk->dk", dF_da2, h1)             # (D, K)

    dF_dh1 = dF_da2 @ W2                                    # (L, M, K)
    dF_da1 = dF_dh1 * (1.0 - h1 ** 2)                       # (L, M, K)
    g_b1 = np.sum(dF_da1, axis=(0, 1))                      # (K,)
    g_W1 = np.einsum("lmk,lmj->kj", dF_da1, z)              # (K, J)

    dF_dz = dF_da1 @ W1                                     # (L, M, J)

    # Through z = mu + sigma * eps and KL terms
    g_mu = np.sum(dF_dz, axis=0) - scale * mu               # (M, J)
    dF_dsigma = np.sum(dF_dz * eps, axis=0)                 # (M, J)
    g_log_var = 0.5 * sigma * dF_dsigma + 0.5 * scale * (1.0 - var)  # (M, J)

    g_b4 = np.sum(g_mu, axis=0)                             # (J,)
    g_W4 = g_mu.T @ h                                       # (J, H)

    g_b5 = np.sum(g_log_var, axis=0)                        # (J,)
    g_W5 = g_log_var.T @ h                                  # (J, H)

    dF_dh = g_mu @ W4 + g_log_var @ W5                      # (M, H)
    dF_da3 = dF_dh * (1.0 - h ** 2)                         # (M, H)
    g_b3 = np.sum(dF_da3, axis=0)                           # (H,)
    g_W3 = dF_da3.T @ X                                     # (H, D)

    raw_grads = {
        "W3": g_W3 - W3,
        "b3": g_b3 - b3,
        "W4": g_W4 - W4,
        "b4": g_b4 - b4,
        "W5": g_W5 - W5,
        "b5": g_b5 - b5,
        "W1": g_W1 - W1,
        "b1": g_b1 - b1,
        "W2": g_W2 - W2,
        "b2": g_b2 - b2,
    }

    # --- Adagrad Ascent Step (non-mutating) ---
    new_params_lists = {}
    new_G_lists = {}
    grads_lists = {}

    for key in params.keys():
        p_curr = np.asarray(params[key], dtype=np.float64)
        g_curr = np.asarray(G[key], dtype=np.float64)
        grad_val = raw_grads[key]

        g_next = g_curr + grad_val ** 2
        p_next = p_curr + lr * grad_val / np.sqrt(g_next + 1e-8)

        grads_lists[key] = grad_val.tolist()
        new_params_lists[key] = p_next.tolist()
        new_G_lists[key] = g_next.tolist()

    return {
        "objective": objective,
        "bound": bound,
        "grads": grads_lists,
        "params": new_params_lists,
        "G": new_G_lists,
    }