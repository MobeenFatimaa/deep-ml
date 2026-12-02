def rmsprop_update(params: list[float], grads: list[float], cache: list[float], 
                   lr: float = 0.01, beta: float = 0.9, epsilon: float = 1e-8) -> tuple[list[float], list[float]]:
    """
    Perform RMSProp optimization update.
    """
    updated_params = []
    updated_cache = []

    for p, g, c in zip(params, grads, cache):
        # Update moving average of squared gradients
        new_cache = beta * c + (1 - beta) * (g ** 2)

        # Update parameter using RMSProp
        new_param = p - lr * g / ((new_cache + epsilon) ** 0.5)

        updated_cache.append(new_cache)
        updated_params.append(new_param)

    return updated_params, updated_cache