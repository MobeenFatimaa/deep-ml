import numpy as np


def vae_loss(
    x: np.ndarray,
    x_reconstructed: np.ndarray,
    mu: np.ndarray,
    log_var: np.ndarray,
) -> tuple:
    """
    Compute the VAE loss (negative ELBO).

    Args:
        x: np.ndarray of shape (batch_size, features), original input
        x_reconstructed: np.ndarray of shape (batch_size, features), reconstructed input
        mu: np.ndarray of shape (batch_size, latent_dim), latent mean
        log_var: np.ndarray of shape (batch_size, latent_dim), latent log-variance

    Returns:
        tuple: (total_loss, reconstruction_loss, kl_divergence) as floats
    """
    x_arr = np.asarray(x, dtype=np.float64)
    x_rec_arr = np.asarray(x_reconstructed, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    log_var_arr = np.asarray(log_var, dtype=np.float64)

    # Mean over batch of sum of squared reconstruction errors per sample
    reconstruction_loss = float(np.mean(np.sum((x_arr - x_rec_arr) ** 2, axis=1)))

    # Mean over batch of KL(N(mu, diag(exp(log_var))) || N(0, I)) per sample
    kl_per_sample = -0.5 * np.sum(
        1.0 + log_var_arr - mu_arr ** 2 - np.exp(log_var_arr),
        axis=1,
    )
    kl_divergence = float(np.mean(kl_per_sample))

    total_loss = float(reconstruction_loss + kl_divergence)
    return (total_loss, reconstruction_loss, kl_divergence)