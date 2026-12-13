def apply_weight_decay(
    parameters: list[list[float]],
    gradients: list[list[float]],
    lr: float,
    weight_decay: float,
    apply_to_all: list[bool],
) -> list[list[float]]:
    """
    Apply weight decay (L2 regularization) to parameters.

    Args:
        parameters: List of parameter arrays
        gradients: List of gradient arrays
        lr: Learning rate
        weight_decay: Weight decay factor
        apply_to_all: Boolean list indicating which parameter groups get weight decay

    Returns:
        Updated parameters
    """
    updated_parameters: list[list[float]] = []

    for param_group, grad_group, apply_decay in zip(
        parameters, gradients, apply_to_all
    ):
        updated_group: list[float] = []
        for p, g in zip(param_group, grad_group):
            effective_grad = g + (weight_decay * p if apply_decay else 0.0)
            updated_group.append(p - lr * effective_grad)
        updated_parameters.append(updated_group)

    return updated_parameters