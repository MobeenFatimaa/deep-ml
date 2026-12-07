import numpy as np


def diffusion_process(
    x_0: np.ndarray,
    betas: np.ndarray,
    timestep: int,
    forward_noise: np.ndarray,
    predicted_noise: np.ndarray,
    backward_noise: np.ndarray = None,
) -> tuple:
    """
    Implement forward and backward diffusion processes.

    Args:
        x_0: Original clean data (any shape)
        betas: Noise schedule array of shape (T,)
        timestep: Current timestep t (1-indexed)
        forward_noise: Noise epsilon for forward diffusion
        predicted_noise: Model's predicted noise for backward diffusion
        backward_noise: Random noise z for stochastic backward step

    Returns:
        tuple: (x_t, x_t_minus_1) - noisy and denoised samples
    """
    x_0 = np.asarray(x_0, dtype=np.float64)
    betas = np.asarray(betas, dtype=np.float64)
    forward_noise = np.asarray(forward_noise, dtype=np.float64)
    predicted_noise = np.asarray(predicted_noise, dtype=np.float64)

    if timestep < 1 or timestep > len(betas):
        raise ValueError(f"timestep must be in [1, {len(betas)}], got {timestep}")

    # Slice betas up to 1-indexed timestep t
    betas_t_slice = betas[:timestep]
    alphas_t_slice = 1.0 - betas_t_slice

    alpha_t = alphas_t_slice[-1]
    beta_t = betas_t_slice[-1]

    alpha_bar_t = np.prod(alphas_t_slice)
    alpha_bar_prev = np.prod(alphas_t_slice[:-1]) if timestep > 1 else 1.0

    # 1. Forward diffusion: q(x_t | x_0)
    sqrt_alpha_bar_t = np.sqrt(alpha_bar_t)
    sqrt_one_minus_alpha_bar_t = np.sqrt(1.0 - alpha_bar_t)
    x_t = sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * forward_noise

    # 2. Backward diffusion: p_theta(x_{t-1} | x_t)
    coef1 = 1.0 / np.sqrt(alpha_t)
    coef2 = beta_t / sqrt_one_minus_alpha_bar_t
    mean = coef1 * (x_t - coef2 * predicted_noise)

    if timestep == 1 or backward_noise is None:
        x_t_minus_1 = mean
    else:
        backward_noise = np.asarray(backward_noise, dtype=np.float64)
        posterior_variance = ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)) * beta_t
        sigma_t = np.sqrt(posterior_variance)
        x_t_minus_1 = mean + sigma_t * backward_noise

    return x_t, x_t_minus_1