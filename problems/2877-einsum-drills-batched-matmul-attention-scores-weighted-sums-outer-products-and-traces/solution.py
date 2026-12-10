import numpy as np


def batched_matmul(A, B):
    """(b, n, m) times (b, m, p) -> (b, n, p), with one np.einsum call."""
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)
    return np.einsum("bnm,bmp->bnp", A_arr, B_arr)


def attention_scores(Q, K):
    """(b, h, s, d) queries and (b, h, t, d) keys -> (b, h, s, t) dot products divided by sqrt(d)."""
    Q_arr = np.asarray(Q, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    d = Q_arr.shape[-1]
    scores = np.einsum("bhsd,bhtd->bhst", Q_arr, K_arr)
    return scores / np.sqrt(float(d))


def weighted_sum(X, w):
    """(b, s, d) vectors and (b, s) weights -> (b, d) weighted sums over the s axis."""
    X_arr = np.asarray(X, dtype=float)
    w_arr = np.asarray(w, dtype=float)
    return np.einsum("bsd,bs->bd", X_arr, w_arr)


def batched_outer(u, v):
    """(b, n) and (b, m) -> (b, n, m) outer products."""
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    return np.einsum("bn,bm->bnm", u_arr, v_arr)


def head_traces(A):
    """(b, h, t, t) -> (b, h) traces."""
    A_arr = np.asarray(A, dtype=float)
    return np.einsum("bhii->bh", A_arr)