import math
import numpy as np


def lag_steps(dt: float, lag: float = 0.6) -> int:
    if not (math.isfinite(dt) and math.isfinite(lag)):
        raise ValueError("dt and lag must be finite numbers.")
    if dt <= 0:
        raise ValueError("dt must be positive.")
    if lag < 0:
        raise ValueError("lag must be non-negative.")

    ratio = lag / dt
    nearest = round(ratio)
    if abs(ratio - nearest) > 1e-9:
        raise ValueError(f"lag ({lag}) is not a whole number of steps of dt ({dt}).")

    return int(nearest)


def step_reward(acc, forecast) -> float:
    acc_arr = np.asarray(acc, dtype=float)
    fc_arr = np.asarray(forecast, dtype=float)
    if acc_arr.shape != (2,) or fc_arr.shape != (2,):
        raise ValueError("acc and forecast must each have shape (2,).")

    e_lat = abs(float(acc_arr[0]) - float(fc_arr[0]))
    e_long = abs(float(acc_arr[1]) - float(fc_arr[1]))
    reward = max(0.0, 3.0 - e_lat - e_long)
    return round(float(reward), 4)


def episode_rewards(acc, forecasts, dt: float, lag: float = 0.6) -> list[float | None]:
    n = lag_steps(dt, lag)

    acc_arr = np.asarray(acc)
    forecasts_arr = np.asarray(forecasts)

    if acc_arr.ndim != 2 or acc_arr.shape[1] != 2:
        raise ValueError(f"acc must have shape (T, 2), got {acc_arr.shape}.")

    T = acc_arr.shape[0]
    if forecasts_arr.ndim != 3 or forecasts_arr.shape[0] != T or forecasts_arr.shape[2] != 2:
        raise ValueError(
            f"forecasts must have shape ({T}, H, 2), got {forecasts_arr.shape}."
        )

    H = forecasts_arr.shape[1]
    if H <= n:
        raise ValueError(f"Forecast horizon H ({H}) must be greater than lag steps n ({n}).")

    rewards: list[float | None] = [None] * min(T, n)
    for t in range(n, T):
        rewards.append(step_reward(acc_arr[t], forecasts_arr[t - n, n]))

    return rewards