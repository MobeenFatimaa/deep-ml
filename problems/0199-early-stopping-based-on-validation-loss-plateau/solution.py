def early_stopping(
    val_losses: list[float], patience: int = 5, min_delta: float = 0.0
) -> list[bool]:
    """
    Determine at each epoch whether training should stop based on validation loss.

    Args:
        val_losses: List of validation losses at each epoch
        patience: Number of epochs to wait for improvement before stopping
        min_delta: Minimum change in validation loss to qualify as improvement

    Returns:
        List of booleans indicating whether to stop at each epoch
    """
    if not val_losses:
        return []

    stop_decisions: list[bool] = [False]
    best_loss = val_losses[0]
    patience_counter = 0

    for loss in val_losses[1:]:
        if loss < best_loss - min_delta:
            best_loss = loss
            patience_counter = 0
        else:
            patience_counter += 1

        stop_decisions.append(patience_counter >= patience)

    return stop_decisions


if __name__ == "__main__":
    result = early_stopping(
        val_losses=[0.5, 0.4, 0.395, 0.395, 0.395],
        patience=3,
        min_delta=0.01,
    )
    print(result)  # [False, False, False, False, True]