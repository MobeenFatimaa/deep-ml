import numpy as np


def micro_batch_grad(w, X, y):
    """Gradient of the mean squared error of one micro-batch with respect to w."""
    w_arr = np.asarray(w, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    mbs = X_arr.shape[0]
    residuals = X_arr @ w_arr - y_arr
    return (2.0 / mbs) * (X_arr.T @ residuals)


def all_reduce_mean(buffers):
    """Return (synced, values_sent): the element-wise mean on every replica and the ring volume 2(N-1)K."""
    if not buffers:
        raise ValueError("buffers must be non-empty")

    arrays = [np.asarray(buf, dtype=float) for buf in buffers]
    N = len(arrays)
    K = arrays[0].size

    mean_buf = np.mean(np.stack(arrays, axis=0), axis=0)
    synced = [mean_buf.copy() for _ in range(N)]
    values_sent = int(2 * (N - 1) * K)
    return synced, values_sent


def dp_accumulation_step(w, batches, lr, sync="last"):
    """One optimizer step with gradient accumulation on dp replicas; sync is 'every' or 'last'."""
    if sync not in ("every", "last"):
        raise ValueError("sync must be 'every' or 'last'")
    if not batches:
        raise ValueError("batches must be non-empty")

    dp = len(batches)
    grad_acc = len(batches[0])
    if grad_acc == 0 or any(len(replica_batches) != grad_acc for replica_batches in batches):
        raise ValueError("every replica must have the same non-zero number of micro-batches")

    mbs = np.asarray(batches[0][0][0], dtype=float).shape[0]
    if mbs == 0:
        raise ValueError("micro-batches must be non-empty")

    for replica_batches in batches:
        for X, y in replica_batches:
            X_arr = np.asarray(X, dtype=float)
            y_arr = np.asarray(y, dtype=float)
            if X_arr.shape[0] != mbs or y_arr.shape[0] != mbs:
                raise ValueError("all micro-batches must have the same number of samples")

    w_arr = np.array(w, dtype=float, copy=True)
    d = w_arr.shape[0]

    buffers = [np.zeros(d, dtype=float) for _ in range(dp)]
    all_reduce_calls = 0
    total_values_sent = 0

    for a in range(grad_acc):
        for r in range(dp):
            X, y = batches[r][a]
            buffers[r] += micro_batch_grad(w_arr, X, y)

        should_sync = (sync == "every") or (sync == "last" and a == grad_acc - 1)
        if should_sync:
            buffers, sent = all_reduce_mean(buffers)
            all_reduce_calls += 1
            total_values_sent += sent

    weights = []
    for r in range(dp):
        w_new = w_arr - lr * (buffers[r] / grad_acc)
        weights.append([round(float(val), 6) for val in w_new])

    return {
        "weights": weights,
        "all_reduce_calls": int(all_reduce_calls),
        "values_sent": int(total_values_sent),
        "global_batch_size": int(mbs * grad_acc * dp),
    }