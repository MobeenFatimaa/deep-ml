import math
import torch


def wsd_lr(step, total_steps, peak_lr, warmup_frac=0.1, decay_frac=0.2, end_lr=0.0, alpha=100.0):
    """Learning rate at a step: linear warmup, constant, then inverse-square-root decay."""
    w = round(warmup_frac * total_steps)
    d = round(decay_frac * total_steps)

    if step < w:
        return peak_lr * step / w

    t_cd = total_steps - d
    if d == 0 or step < t_cd:
        return peak_lr

    def h(x):
        return 1.0 / math.sqrt(1.0 + alpha * x) - 1.0

    x = min((step - t_cd) / d, 1.0)
    return peak_lr + (end_lr - peak_lr) * (h(x) / h(1.0))


def make_wsd_scheduler(optimizer, total_steps, warmup_frac=0.1, decay_frac=0.2, end_frac=0.0, alpha=100.0):
    """LambdaLR applying the schedule on top of each group's own learning rate."""
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: wsd_lr(
            step=step,
            total_steps=total_steps,
            peak_lr=1.0,
            warmup_frac=warmup_frac,
            decay_frac=decay_frac,
            end_lr=end_frac,
            alpha=alpha,
        ),
    )