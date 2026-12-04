import numpy as np


def _encode(X, W_enc, b_enc):
    """Compute ReLU feature activations for 2D array X of shape (T, D)."""
    X_arr = np.asarray(X, dtype=float)
    W_enc_arr = np.asarray(W_enc, dtype=float)
    b_enc_arr = np.asarray(b_enc, dtype=float)
    pre_act = X_arr @ W_enc_arr.T + b_enc_arr
    return np.maximum(0.0, pre_act)


def max_activations(X_data, W_enc, b_enc):
    """Return each feature's largest activity over the rows of X_data."""
    acts = _encode(X_data, W_enc, b_enc)
    return np.max(acts, axis=0)


def decompose(X, W_enc, b_enc, W_dec, b_dec):
    """Return (SAE reconstruction, reconstruction error) for every row of X."""
    X_arr = np.asarray(X, dtype=float)
    W_dec_arr = np.asarray(W_dec, dtype=float)
    b_dec_arr = np.asarray(b_dec, dtype=float)

    acts = _encode(X_arr, W_enc, b_enc)
    recon = acts @ W_dec_arr.T + b_dec_arr
    error = X_arr - recon
    return recon, error


def clamp_feature(X, W_enc, b_enc, W_dec, b_dec, j, multiple, max_act):
    """Return X with feature j clamped to multiple * max_act[j] at every position, error term kept."""
    X_arr = np.asarray(X, dtype=float)
    W_dec_arr = np.asarray(W_dec, dtype=float)
    b_dec_arr = np.asarray(b_dec, dtype=float)
    max_act_arr = np.asarray(max_act, dtype=float)

    was_1d = X_arr.ndim == 1
    X_2d = X_arr[np.newaxis, :] if was_1d else X_arr

    acts = _encode(X_2d, W_enc, b_enc)
    recon = acts @ W_dec_arr.T + b_dec_arr
    error = X_2d - recon

    clamped_acts = acts.copy()
    clamped_acts[:, j] = multiple * max_act_arr[j]
    mod_recon = clamped_acts @ W_dec_arr.T + b_dec_arr
    steered = mod_recon + error

    return steered[0] if was_1d else steered