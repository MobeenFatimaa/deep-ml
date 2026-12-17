import numpy as np

# ---- provided (the fixed 2 x 2 filters of the perceptual stand-in: do not change)
FILTERS = np.array([
    [[0.25, 0.25], [0.25, 0.25]],    # local brightness
    [[0.5, -0.5], [0.5, -0.5]],      # left minus right
    [[0.5, 0.5], [-0.5, -0.5]],      # top minus bottom
    [[0.5, -0.5], [-0.5, 0.5]],      # diagonal
])
MSE_WEIGHT = 25.0
PERCEPTUAL_WEIGHT = 10.0
# ---- end provided


def to_unit_range(img):
    """Scale pixel values from [0, 255] to [-1, 1]."""
    arr = np.asarray(img, dtype=float)
    if arr.size > 0 and (np.any(arr < 0.0) or np.any(arr > 255.0)):
        raise ValueError("Image values must lie within [0, 255].")
    return arr / 127.5 - 1.0


def _layer_distance(g_a, g_b):
    """Compute mean squared L2 distance of unit-normalised 2x2 filter features."""
    h, w = g_a.shape
    # patches shape: (h - 1, w - 1, 2, 2)
    patches_a = np.lib.stride_tricks.sliding_window_view(g_a, (2, 2))
    patches_b = np.lib.stride_tricks.sliding_window_view(g_b, (2, 2))

    # features shape: (h - 1, w - 1, 4)
    feat_a = np.einsum("ijuv,fuv->ijf", patches_a, FILTERS)
    feat_b = np.einsum("ijuv,fuv->ijf", patches_b, FILTERS)

    norm_a = np.linalg.norm(feat_a, axis=-1, keepdims=True) + 1e-10
    norm_b = np.linalg.norm(feat_b, axis=-1, keepdims=True) + 1e-10

    unit_a = feat_a / norm_a
    unit_b = feat_b / norm_b

    sq_diff = np.sum((unit_a - unit_b) ** 2, axis=-1)
    return float(np.mean(sq_diff))


def _pool_2x2(g):
    """2x2 average pooling with stride 2, dropping trailing odd row/column."""
    h, w = g.shape
    h_even = h - (h % 2)
    w_even = w - (w % 2)
    trimmed = g[:h_even, :w_even]
    return trimmed.reshape(h_even // 2, 2, w_even // 2, 2).mean(axis=(1, 3))


def perceptual_distance(a, b):
    """The perceptual stand-in on two scaled (H, W, 3) images: two layers of unit-normalised 2 x 2 filter features."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)

    if a_arr.ndim != 3 or a_arr.shape[2] != 3:
        raise ValueError("a must have shape (H, W, 3).")
    if b_arr.ndim != 3 or b_arr.shape[2] != 3:
        raise ValueError("b must have shape (H, W, 3).")
    if a_arr.shape != b_arr.shape:
        raise ValueError("a and b must have the same shape.")

    H, W, _ = a_arr.shape
    if H < 4 or W < 4:
        raise ValueError("Image height and width must both be at least 4.")

    g_a = np.mean(a_arr, axis=2)
    g_b = np.mean(b_arr, axis=2)

    layer1 = _layer_distance(g_a, g_b)
    layer2 = _layer_distance(_pool_2x2(g_a), _pool_2x2(g_b))
    return float(layer1 + layer2)


def view_terms(true_img, recon_img):
    """Scale both [0, 255] images and return (mse, perceptual)."""
    a = to_unit_range(true_img)
    b = to_unit_range(recon_img)

    if a.ndim != 3 or a.shape[2] != 3 or b.ndim != 3 or b.shape[2] != 3 or a.shape != b.shape:
        raise ValueError("true_img and recon_img must both have the same (H, W, 3) shape.")

    mse = float(np.mean((a - b) ** 2))
    perc = perceptual_distance(a, b)
    return mse, perc


def unvision_loss(narrow, narrow_recon, wide, wide_recon):
    """25 MSE + 10 perceptual per view, averaged over the narrow and wide views."""
    n_mse, n_perc = view_terms(narrow, narrow_recon)
    w_mse, w_perc = view_terms(wide, wide_recon)

    n_loss = MSE_WEIGHT * n_mse + PERCEPTUAL_WEIGHT * n_perc
    w_loss = MSE_WEIGHT * w_mse + PERCEPTUAL_WEIGHT * w_perc
    total = 0.5 * (n_loss + w_loss)

    return {
        "narrow": {
            "mse": round(n_mse, 4),
            "perceptual": round(n_perc, 4),
            "loss": round(n_loss, 4),
        },
        "wide": {
            "mse": round(w_mse, 4),
            "perceptual": round(w_perc, 4),
            "loss": round(w_loss, 4),
        },
        "total": round(total, 4),
    }