import numpy as np


def volume_bars_sampling(
    prices: np.ndarray, volumes: np.ndarray, volume_threshold: float
) -> list:
    """
    Generate volume bars from tick/trade data.

    Args:
        prices: Array of trade prices for each trade/tick
        volumes: Array of trade volumes corresponding to each price
        volume_threshold: Volume threshold that triggers formation of a new bar

    Returns:
        List of bars, where each bar is [open, high, low, close, total_volume]
        All values rounded to 4 decimal places
    """
    prices_arr = np.asarray(prices, dtype=np.float64)
    volumes_arr = np.asarray(volumes, dtype=np.float64)

    if len(prices_arr) == 0 or len(volumes_arr) == 0:
        return []
    if len(prices_arr) != len(volumes_arr):
        raise ValueError("prices and volumes must have the same length.")
    if volume_threshold <= 0:
        raise ValueError("volume_threshold must be positive.")

    bars = []
    open_price = None
    high_price = None
    low_price = None
    close_price = None
    cum_volume = 0.0

    for p, v in zip(prices_arr, volumes_arr):
        if cum_volume == 0.0 and open_price is None:
            open_price = p
            high_price = p
            low_price = p
        else:
            high_price = max(high_price, p)
            low_price = min(low_price, p)

        close_price = p
        cum_volume += v

        if cum_volume >= volume_threshold:
            bars.append([
                round(float(open_price), 4),
                round(float(high_price), 4),
                round(float(low_price), 4),
                round(float(close_price), 4),
                round(float(cum_volume), 4),
            ])
            open_price = None
            high_price = None
            low_price = None
            close_price = None
            cum_volume = 0.0

    # Trailing incomplete bar, if any trades remain
    if open_price is not None:
        bars.append([
            round(float(open_price), 4),
            round(float(high_price), 4),
            round(float(low_price), 4),
            round(float(close_price), 4),
            round(float(cum_volume), 4),
        ])

    return bars