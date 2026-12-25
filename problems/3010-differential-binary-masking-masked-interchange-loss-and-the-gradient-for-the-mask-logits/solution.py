import numpy as np


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def _softmax(logits):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def _validate_inputs(H_base, H_source, mask_logits, T, hard=False):
    hb = np.asarray(H_base, dtype=np.float64)
    hs = np.asarray(H_source, dtype=np.float64)
    if hb.ndim != 2 or hs.ndim != 2 or hb.shape != hs.shape:
        raise ValueError(
            f"H_base and H_source must be 2-D arrays with the same shape; "
            f"got {hb.shape} and {hs.shape}."
        )
    _, d = hb.shape
    logits = np.asarray(mask_logits, dtype=np.float64)
    if logits.ndim != 1 or logits.shape[0] != d:
        raise ValueError(f"mask_logits must have length {d}; got shape {logits.shape}.")
    if not hard and T <= 0:
        raise ValueError(f"T must be > 0 for soft masking; got {T}.")
    return hb, hs, logits


def hard_mask(mask_logits):
    """List of ints: 1 where the logit is greater than 0, else 0."""
    logits = np.asarray(mask_logits)
    return [1 if float(x) > 0.0 else 0 for x in logits]


def masked_interchange(H_base, H_source, mask_logits, T, hard=False):
    """(N, d) array (1 - m) * H_base + m * H_source with m = sigmoid(mask_logits / T), or the hard mask."""
    hb, hs, logits = _validate_inputs(H_base, H_source, mask_logits, T, hard=hard)
    if hard:
        m = np.asarray(hard_mask(logits), dtype=np.float64)
    else:
        m = _sigmoid(logits / T)
    return (1.0 - m) * hb + m * hs


def dbm_loss(H_base, H_source, labels, W, b, mask_logits, T, lam):
    """Mean cross-entropy of softmax(W h' + b) at the labels plus lam times the sum of the soft mask."""
    hb, hs, logits = _validate_inputs(H_base, H_source, mask_logits, T, hard=False)
    m = _sigmoid(logits / T)
    h_mix = (1.0 - m) * hb + m * hs

    W_arr = np.asarray(W, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)

    z = h_mix @ W_arr.T + b_arr
    shifted = z - np.max(z, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))

    n = hb.shape[0]
    ce = -np.mean(log_probs[np.arange(n), y])
    penalty = float(lam) * float(np.sum(m))
    return float(ce + penalty)


def dbm_grad(H_base, H_source, labels, W, b, mask_logits, T, lam):
    """Gradient of dbm_loss with respect to mask_logits, as an array of length d."""
    hb, hs, logits = _validate_inputs(H_base, H_source, mask_logits, T, hard=False)
    m = _sigmoid(logits / T)
    h_mix = (1.0 - m) * hb + m * hs

    W_arr = np.asarray(W, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)

    z = h_mix @ W_arr.T + b_arr
    probs = _softmax(z)

    n = hb.shape[0]
    grad_z = probs.copy()
    grad_z[np.arange(n), y] -= 1.0
    grad_z /= n

    grad_h_mix = grad_z @ W_arr
    delta_h = hs - hb
    grad_m = np.sum(grad_h_mix * delta_h, axis=0) + float(lam)

    d_m_d_logits = (m * (1.0 - m)) / float(T)
    return grad_m * d_m_d_logits