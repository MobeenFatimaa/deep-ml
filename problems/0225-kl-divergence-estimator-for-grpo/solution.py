import numpy as np


def kl_divergence_estimator(
    pi_theta: np.ndarray, pi_ref: np.ndarray
) -> np.ndarray:
  """
    Compute the unbiased KL divergence estimator used in GRPO.
    
    Formula: D_KL = (pi_ref / pi_theta) - log(pi_ref / pi_theta) - 1
    
    Args:
        pi_theta: Current policy probabilities for each sample
        pi_ref: Reference policy probabilities for each sample
        
    Returns:
        Array of KL divergence estimates (one per sample)
    """
  theta_probs = np.asarray(pi_theta, dtype=np.float64)
  ref_probs = np.asarray(pi_ref, dtype=np.float64)

  ratio = ref_probs / theta_probs
  kl = ratio - np.log(ratio) - 1.0
  return kl