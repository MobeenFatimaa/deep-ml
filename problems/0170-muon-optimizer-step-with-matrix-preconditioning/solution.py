import numpy as np


def newton_schulz5(G, steps=5, eps=1e-7):
  """
    Approximate orthogonalization of a 2D matrix G using Newton-Schulz iteration.
    """
  a, b, c = 3.4445, -4.7750, 2.0315

  # Initial normalization by Frobenius norm + eps
  X = G / (np.linalg.norm(G) + eps)

  # If more rows than columns, iterate on X^T and transpose back at the end
  transposed = X.shape[0] > X.shape[1]
  if transposed:
    X = X.T

  for _ in range(steps):
    A = X @ X.T
    # Quintic Newton-Schulz polynomial update: X <- a*X + (b*A + c*A^2)*X
    X = a * X + (b * A + c * (A @ A)) @ X

  if transposed:
    X = X.T

  return X


def muon_step(theta, B, grad, eta, mu, ns_steps=5, eps=1e-7):
  """
    theta: np.ndarray, shape (M, N)
    B: np.ndarray, shape (M, N)
    grad: np.ndarray, shape (M, N)
    eta: float (learning rate)
    mu: float (momentum coefficient)
    ns_steps: int (Newton-Schulz steps)
    eps: float (numerical stability)
    Returns: updated theta, updated B
    """
  # 1. Update momentum buffer
  B_new = mu * B + grad

  # 2. Compute orthogonalized update matrix via Newton-Schulz
  O = newton_schulz5(B_new, steps=ns_steps, eps=eps)

  # 3. Compute scaling factor: sqrt(M * N) / (||B_new||_F + eps)
  M, N = B_new.shape
  scale = np.sqrt(M * N) / (np.linalg.norm(B_new) + eps)

  # 4. Update parameters: theta_new = theta - eta * scale * O
  theta_new = theta - eta * scale * O

  return theta_new, B_new