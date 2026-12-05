import numpy as np


def gaussian_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Implements Gaussian Naive Bayes classifier.

    Args:
        X_train: Training features (shape: N_train x D)
        y_train: Training labels (shape: N_train)
        X_test: Test features (shape: N_test x D)

    Returns:
        Predicted class labels for X_test (shape: N_test)
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test, dtype=np.float64)

    n_train = X_train.shape[0]
    classes = np.unique(y_train)
    n_classes = len(classes)
    n_test = X_test.shape[0]

    eps = 1e-9
    means = np.zeros((n_classes, X_train.shape[1]), dtype=np.float64)
    variances = np.zeros((n_classes, X_train.shape[1]), dtype=np.float64)
    log_priors = np.zeros(n_classes, dtype=np.float64)

    for idx, c in enumerate(classes):
        X_c = X_train[y_train == c]
        means[idx] = np.mean(X_c, axis=0)
        variances[idx] = np.var(X_c, axis=0) + eps
        log_priors[idx] = np.log(X_c.shape[0] / n_train)

    # Shape: (n_test, n_classes, n_features)
    x_expanded = X_test[:, np.newaxis, :]
    mean_expanded = means[np.newaxis, :, :]
    var_expanded = variances[np.newaxis, :, :]

    log_likelihoods = -0.5 * (
        np.log(2.0 * np.pi * var_expanded)
        + ((x_expanded - mean_expanded) ** 2) / var_expanded
    )

    # Sum across features and add log priors -> shape: (n_test, n_classes)
    log_posteriors = log_priors[np.newaxis, :] + np.sum(log_likelihoods, axis=2)

    best_indices = np.argmax(log_posteriors, axis=1)
    return classes[best_indices]