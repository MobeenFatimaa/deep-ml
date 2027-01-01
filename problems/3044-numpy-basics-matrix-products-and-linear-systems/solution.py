import numpy as np


def predict(X, w, b):
    """Return the dot product of each row of X with w, plus b."""
    return X @ w + b


def gram_matrix(X):
    """Return X transposed times X."""
    return X.T @ X


def solve_system(A, b):
    """Return x with A x = b, or None if A is singular."""
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None


def fit_line(x, y):
    """Return (slope, intercept) of the least squares line."""
    X = np.column_stack((x, np.ones(len(x))))

    A = gram_matrix(X)
    b = X.T @ y

    theta = solve_system(A, b)

    return float(theta[0]), float(theta[1])