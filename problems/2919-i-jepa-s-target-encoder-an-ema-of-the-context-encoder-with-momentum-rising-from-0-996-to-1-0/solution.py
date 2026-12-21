import numpy as np


def momentum_at(step, total_steps, m_start=0.996, m_end=1.0):
    if total_steps < 1:
        raise ValueError(f"total_steps must be at least 1, got {total_steps}.")
    if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
        raise ValueError(f"step must be an integer in [0, {total_steps - 1}], got {step!r}.")
    if step < 0 or step >= total_steps:
        raise ValueError(f"step must be in [0, {total_steps - 1}], got {step}.")

    start = float(m_start)
    end = float(m_end)
    if total_steps == 1:
        return start
    return float(start + (end - start) * step / (total_steps - 1))


def ema_update(target, context, m):
    if target.keys() != context.keys():
        raise ValueError(
            f"Encoder parameter keys mismatch: target={sorted(target.keys())} "
            f"vs context={sorted(context.keys())}."
        )

    momentum = float(m)
    one_minus_m = 1.0 - momentum
    return {
        name: momentum * np.asarray(target[name], dtype=float)
        + one_minus_m * np.asarray(context[name], dtype=float)
        for name in target
    }


def track_target(snapshots, m_start=0.996, m_end=1.0):
    if not snapshots:
        raise ValueError("snapshots must not be empty.")

    init_encoder = {
        name: np.array(arr, dtype=float, copy=True)
        for name, arr in snapshots[0].items()
    }
    targets = [init_encoder]

    total_steps = len(snapshots) - 1
    for t in range(total_steps):
        m_t = momentum_at(t, total_steps, m_start=m_start, m_end=m_end)
        next_target = ema_update(targets[-1], snapshots[t + 1], m_t)
        targets.append(next_target)

    return targets