import numpy as np


def transe_distance(E, R, triples):
    E = np.asarray(E, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    triples = np.asarray(triples, dtype=np.int64)

    if triples.size == 0:
        return np.empty((0,), dtype=np.float64)

    h, r, t = triples[:, 0], triples[:, 1], triples[:, 2]
    diff = E[h] + R[r] - E[t]
    return np.linalg.norm(diff, axis=1)


def corrupt_triples(triples, replacements, mode):
    corrupted = np.array(triples, dtype=np.int64, copy=True)
    replacements = np.asarray(replacements, dtype=np.int64)

    if mode == "head":
        corrupted[:, 0] = replacements
    elif mode == "tail":
        corrupted[:, 2] = replacements
    else:
        raise ValueError(f"Invalid mode '{mode}'. Expected 'head' or 'tail'.")

    return corrupted


def margin_loss(d_pos, d_neg, margin):
    d_pos = np.asarray(d_pos, dtype=np.float64)
    d_neg = np.asarray(d_neg, dtype=np.float64)

    if d_pos.size == 0:
        return 0.0

    hinge = np.maximum(0.0, float(margin) + d_pos - d_neg)
    return float(np.mean(hinge))


def transe_step(E, R, pos, neg, margin, lr):
    E_new = np.array(E, dtype=np.float64, copy=True)
    R_new = np.array(R, dtype=np.float64, copy=True)
    pos = np.asarray(pos, dtype=np.int64)
    neg = np.asarray(neg, dtype=np.int64)

    m = pos.shape[0]
    if m == 0:
        norms = np.linalg.norm(E_new, axis=1, keepdims=True)
        E_new = E_new / np.maximum(norms, 1e-12)
        return E_new, R_new, 0.0

    h_p, r_p, t_p = pos[:, 0], pos[:, 1], pos[:, 2]
    h_n, r_n, t_n = neg[:, 0], neg[:, 1], neg[:, 2]

    diff_pos = E_new[h_p] + R_new[r_p] - E_new[t_p]
    diff_neg = E_new[h_n] + R_new[r_n] - E_new[t_n]

    d_pos = np.linalg.norm(diff_pos, axis=1)
    d_neg = np.linalg.norm(diff_neg, axis=1)

    hinge = float(margin) + d_pos - d_neg
    loss_before = float(np.mean(np.maximum(0.0, hinge)))

    active_mask = hinge > 0.0
    grad_E = np.zeros_like(E_new)
    grad_R = np.zeros_like(R_new)

    if np.any(active_mask):
        eps = 1e-12

        # Unit vectors for active positive and negative triples
        u_pos = diff_pos[active_mask] / np.maximum(d_pos[active_mask, None], eps)
        u_neg = diff_neg[active_mask] / np.maximum(d_neg[active_mask, None], eps)

        # For loss L = mean(max(0, margin + d_pos - d_neg)):
        # d(d_pos)/dh = u_pos, d(d_pos)/dr = u_pos, d(d_pos)/dt = -u_pos
        # d(-d_neg)/dh = -u_neg, d(-d_neg)/dr = -u_neg, d(-d_neg)/dt = +u_neg
        np.add.at(grad_E, h_p[active_mask], u_pos)
        np.add.at(grad_E, t_p[active_mask], -u_pos)
        np.add.at(grad_R, r_p[active_mask], u_pos)

        np.add.at(grad_E, h_n[active_mask], -u_neg)
        np.add.at(grad_E, t_n[active_mask], u_neg)
        np.add.at(grad_R, r_n[active_mask], -u_neg)

        grad_E /= m
        grad_R /= m

        E_new -= float(lr) * grad_E
        R_new -= float(lr) * grad_R

    # Rescale every entity row to unit L2 norm
    norms = np.linalg.norm(E_new, axis=1, keepdims=True)
    E_new = E_new / np.maximum(norms, 1e-12)

    return E_new, R_new, loss_before


def rank_tail(E, R, h, r, t):
    E = np.asarray(E, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    target = E[int(h)] + R[int(r)]
    dists = np.linalg.norm(E - target, axis=1)
    true_dist = dists[int(t)]

    strictly_closer = np.sum(dists < true_dist)
    return int(1 + strictly_closer)