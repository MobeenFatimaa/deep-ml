import numpy as np


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0))),
        np.exp(np.clip(x, -500.0, 500.0)) / (1.0 + np.exp(np.clip(x, -500.0, 500.0))),
    )


def _bce_from_logits(logits, targets):
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    # BCE(sigmoid(z), t) = log(1 + exp(z)) - t * z, stable for large |z|.
    return np.mean(np.logaddexp(0.0, logits) - targets * logits)


def act_losses(q, q_next, y_hat, y_true, last_step=False):
    """Return (halt_loss, continue_loss, halt) for HRM's ACT head."""
    q = np.asarray(q, dtype=np.float64)
    q_next = np.asarray(q_next, dtype=np.float64)
    y_hat = np.asarray(y_hat)
    y_true = np.asarray(y_true)

    halt_target = np.all(y_hat == y_true, axis=1).astype(np.float64)

    if last_step:
        next_target_logit = q_next[:, 0]
    else:
        next_target_logit = np.maximum(q_next[:, 0], q_next[:, 1])
    continue_target = _sigmoid(next_target_logit)

    halt_loss = 0.5 * _bce_from_logits(q[:, 0], halt_target)
    continue_loss = 0.5 * _bce_from_logits(q[:, 1], continue_target)
    halt = [bool(v) for v in (q[:, 0] > q[:, 1])]

    return float(halt_loss), float(continue_loss), halt