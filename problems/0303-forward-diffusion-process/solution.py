import numpy as np


def forward_diffusion(
    x_0: np.ndarray,
    t: int,
    beta_start: float,
    beta_end: float,
    num_timesteps: int,
    noise: np.ndarray,
) -> np.ndarray:
    """
    Apply forward diffusion process to add noise to input data.

    Args:
        x_0: Original input data (numpy array)
        t: Timestep (1-indexed, from 1 to num_timesteps)
        beta_start: Starting value of linear beta schedule
        beta_end: Ending value of linear beta schedule
        num_timesteps: Total number of diffusion timesteps
        noise: Noise array (same shape as x_0)

    Returns:
        Noisy sample x_t as numpy array
    """
    if not (1 <= t <= num_timesteps):
        raise ValueError(
            f"Timestep t={t} must be between 1 and num_timesteps={num_timesteps}."
        )

    x_0_arr = np.asarray(x_0, dtype=np.float64)
    noise_arr = np.asarray(noise, dtype=np.float64)

    betas = np.linspace(beta_start, beta_end, num_timesteps, dtype=np.float64)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)

    alpha_bar_t = alpha_bars[t - 1]
    x_t = np.sqrt(alpha_bar_t) * x_0_arr + np.sqrt(1.0 - alpha_bar_t) * noise_arr
    return x_t