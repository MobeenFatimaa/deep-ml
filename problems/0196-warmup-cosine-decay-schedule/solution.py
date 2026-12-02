import math

def warmup_cosine_schedule(T: int, W: int, lr_max: float, lr_min: float) -> list[float]:
    """
    Compute learning rate schedule with linear warmup and cosine decay.
    """
    learning_rates = []

    for step in range(T):
        if step < W:
            # Linear warmup
            lr = lr_max * step / W
        else:
            # Cosine decay
            progress = (step - W) / (T - W)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (
                1 + math.cos(math.pi * progress)
            )

        learning_rates.append(lr)

    return learning_rates