import numpy as np


def _diff_weight_vector(W_out, target, baseline):
    """
    Compute the effective output readout vector w_diff of shape (H,) for:
      logit_target - logit_baseline (or logit_target - mean(logits)).
    """
    W_out = np.asarray(W_out, dtype=np.float64)  # (V, H)
    t_idx = int(target)
    if isinstance(baseline, str) and baseline == "mean":
        return W_out[t_idx] - np.mean(W_out, axis=0)
    b_idx = int(baseline)
    return W_out[t_idx] - W_out[b_idx]


def logit_diff(x, down, target, baseline):
    """Return the target logit minus the baseline logit (or minus the mean logit)."""
    x_arr = np.asarray(x, dtype=np.float64)  # (D,)
    W_mid, W_out = down
    W_mid = np.asarray(W_mid, dtype=np.float64)  # (H, D)
    W_out = np.asarray(W_out, dtype=np.float64)  # (V, H)

    h = np.tanh(W_mid @ x_arr)  # (H,)
    w_diff = _diff_weight_vector(W_out, target, baseline)  # (H,)
    return float(w_diff @ h)


def logit_diff_grad(x, down, target, baseline):
    """Return the gradient of logit_diff with respect to x."""
    x_arr = np.asarray(x, dtype=np.float64)  # (D,)
    W_mid, W_out = down
    W_mid = np.asarray(W_mid, dtype=np.float64)  # (H, D)
    W_out = np.asarray(W_out, dtype=np.float64)  # (V, H)

    h = np.tanh(W_mid @ x_arr)  # (H,)
    w_diff = _diff_weight_vector(W_out, target, baseline)  # (H,)

    # d(logit_diff)/dh = w_diff, dh/d(W_mid @ x) = 1 - tanh^2(...) = 1 - h^2
    grad_h = w_diff * (1.0 - h ** 2)  # (H,)
    return W_mid.T @ grad_h  # (D,)


def attributions_and_ablations(x, sae, down, target, baseline):
    """Return (feature activations, attributions, ablation effects), each of shape (F,)."""
    x_arr = np.asarray(x, dtype=np.float64)  # (D,)
    W_enc, b_enc, W_dec, _ = sae
    W_enc = np.asarray(W_enc, dtype=np.float64)  # (F, D)
    b_enc = np.asarray(b_enc, dtype=np.float64)  # (F,)
    W_dec = np.asarray(W_dec, dtype=np.float64)  # (D, F)

    # Feature activations f_i = ReLU(W_enc @ x + b_enc)
    f = np.maximum(0.0, W_enc @ x_arr + b_enc)  # (F,)

    # Decoder column norms ||W_{., i}^{dec}||_2, shape (F,)
    dec_norms = np.linalg.norm(W_dec, axis=0)  # (F,)
    acts = f * dec_norms  # (F,)

    # Gradient g at residual stream x
    g = logit_diff_grad(x_arr, down, target, baseline)  # (D,)

    # Dot product of g with each decoder column W_{., i}^{dec}: (W_dec.T @ g)[i] = g . W_{., i}^{dec}
    g_dot_dec = W_dec.T @ g  # (F,)
    attr = f * g_dot_dec  # (F,)

    # Ablation effects: logit_diff(x) - logit_diff(x - f_i * W_{., i}^{dec})
    base_diff = logit_diff(x_arr, down, target, baseline)
    F = f.shape[0]
    abl = np.zeros(F, dtype=np.float64)

    active_indices = np.flatnonzero(f > 0.0)
    for idx in active_indices:
        # Subtract f[idx] * W_dec[:, idx] from x
        x_abl = x_arr - f[idx] * W_dec[:, idx]
        abl[idx] = base_diff - logit_diff(x_abl, down, target, baseline)

    return acts, attr, abl


def _pearson_corr(a, b):
    if a.size < 2 or b.size < 2:
        return 0.0
    a_c = a - np.mean(a)
    b_c = b - np.mean(b)
    denom = np.sqrt(np.sum(a_c ** 2) * np.sum(b_c ** 2))
    if denom == 0.0 or np.isnan(denom):
        return 0.0
    return float(np.sum(a_c * b_c) / denom)


def _top_k_set(values, active_indices, k):
    if k <= 0 or active_indices.size == 0:
        return set()
    # Sort active indices by descending value, breaking ties by smaller feature index
    ranked = sorted(active_indices.tolist(), key=lambda i: (-float(values[i]), int(i)))
    return set(ranked[: min(int(k), len(ranked))])


def compare_rankings(acts, attr, abl, k):
    """Return correlations with the ablation effects and top-k overlaps, over active features."""
    acts_arr = np.asarray(acts, dtype=np.float64)
    attr_arr = np.asarray(attr, dtype=np.float64)
    abl_arr = np.asarray(abl, dtype=np.float64)

    active_mask = acts_arr > 0.0
    active_indices = np.flatnonzero(active_mask)

    if active_indices.size < 2:
        corr_attr_abl = 0.0
        corr_act_abl = 0.0
    else:
        a_act = acts_arr[active_mask]
        a_attr = attr_arr[active_mask]
        a_abl = abl_arr[active_mask]
        corr_attr_abl = _pearson_corr(a_attr, a_abl)
        corr_act_abl = _pearson_corr(a_act, a_abl)

    abl_top_k = _top_k_set(abl_arr, active_indices, k)
    attr_top_k = _top_k_set(attr_arr, active_indices, k)
    act_top_k = _top_k_set(acts_arr, active_indices, k)

    return {
        "corr_attr_abl": corr_attr_abl,
        "corr_act_abl": corr_act_abl,
        "overlap_attr": int(len(attr_top_k & abl_top_k)),
        "overlap_act": int(len(act_top_k & abl_top_k)),
    }