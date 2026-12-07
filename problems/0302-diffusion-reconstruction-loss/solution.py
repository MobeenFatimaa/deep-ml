import numpy as np


def diffusion_loss(
    x_0: np.ndarray,
    t: int,
    beta_start: float,
    beta_end: float,
    num_timesteps: int,
    noise: np.ndarray,
    predicted_noise: np.ndarray,
) -> float:
    """
    Compute the reconstruction loss for diffusion model training.

    Args:
        x_0: Original input data (numpy array)
        t: Timestep (1-indexed, from 1 to num_timesteps)
        beta_start: Starting value of linear beta schedule
        beta_end: Ending value of linear beta schedule
        num_timesteps: Total number of diffusion timesteps
        noise: True noise array (same shape as x_0)
        predicted_noise: Model's predicted noise (same shape as x_0)

    Returns:
        Mean squared error loss (float)
    """
    if t < 1 or t > num_timesteps:
        raise ValueError(f"timestep t must be in [1, {num_timesteps}], got {t}")

    x_0 = np.asarray(x_0, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    predicted_noise = np.asarray(predicted_noise, dtype=np.float64)

    betas = np.linspace(beta_start, beta_end, num_timesteps, dtype=np.float64)
    alphas = 1.0 - betas
    alpha_bar = np.cumprod(alphas)

    alpha_bar_t = alpha_bar[t - 1]
    sqrt_alpha_bar_t = np.sqrt(alpha_bar_t)
    sqrt_one_minus_alpha_bar_t = np.sqrt(1.0 - alpha_bar_t)

    # 1. Forward diffusion: q(x_t | x_0)
    x_t = sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise

    # 2. Reconstruct x_0 from x_t and predicted_noise
    x_0_reconstructed = (x_t - sqrt_one_minus_alpha_bar_t * predicted_noise) / sqrt_alpha_bar_t

    # 3. Mean squared error between original and reconstructed x_0
    mse = np.mean((x_0 - x_0_reconstructed) ** 2)
    return float(mse)