# --- cell 1 ---
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _extract_meta_features(base_models, X):
    """
    Build rich meta-features from base model probabilities and cross-model
    agreement/disagreement structure on X.
    """
    probs_list = [np.asarray(m.predict_proba(X), dtype=np.float64) for m in base_models]
    preds_list = [np.asarray(m.predict(X), dtype=int) for m in base_models]

    # Shape: (K, n, C)
    probs_stack = np.stack(probs_list, axis=0)
    # Shape: (K, n)
    preds_stack = np.stack(preds_list, axis=0)

    k_models, n_samples, n_classes = probs_stack.shape

    # 1. Flattened class probabilities across models: (n, K * C)
    flat_probs = np.transpose(probs_stack, (1, 0, 2)).reshape(n_samples, k_models * n_classes)

    # 2. Mean and standard deviation (disagreement) across models per class: (n, C) each
    mean_probs = np.mean(probs_stack, axis=0)
    std_probs = np.std(probs_stack, axis=0)

    # 3. Per-model entropy (uncertainty) and max confidence: (n, K) each
    eps = 1e-12
    clipped = np.clip(probs_stack, eps, 1.0 - eps)
    entropies = -np.sum(clipped * np.log(clipped), axis=2).T  # (n, K)
    max_confs = np.max(probs_stack, axis=2).T  # (n, K)

    # 4. Pairwise & class-wise hard-prediction vote fractions: (n, C)
    vote_counts = np.zeros((n_samples, n_classes), dtype=np.float64)
    for c in range(n_classes):
        vote_counts[:, c] = np.mean(preds_stack == c, axis=0)

    # 5. Overall model agreement rate per sample (fraction of pairs agreeing): (n, 1)
    if k_models > 1:
        agree_pairs = []
        for i in range(k_models):
            for j in range(i + 1, k_models):
                agree_pairs.append((preds_stack[i] == preds_stack[j]).astype(np.float64))
        pairwise_agreement = np.mean(np.stack(agree_pairs, axis=0), axis=0, keepdims=True).T
    else:
        pairwise_agreement = np.ones((n_samples, 1), dtype=np.float64)

    return np.hstack([
        flat_probs,
        mean_probs,
        std_probs,
        vote_counts,
        entropies,
        max_confs,
        pairwise_agreement,
    ])


def train_ensemble(base_models, X_val, y_val):
    """
    Combine K pre-trained base classifiers into an ensemble that extracts
    information from model probabilities and inter-model disagreement on X_val.
    """
    X_val = np.asarray(X_val)
    y_val = np.asarray(y_val, dtype=int)

    scaler = StandardScaler()
    Z_val = _extract_meta_features(base_models, X_val)
    Z_val_scaled = scaler.fit_transform(Z_val)

    # Regularized multinomial logistic regression works well on small validation sets
    meta_clf = LogisticRegression(
        C=0.5,
        max_iter=1000,
    )
    meta_clf.fit(Z_val_scaled, y_val)

    def predict(X):
        X_arr = np.asarray(X)
        Z = _extract_meta_features(base_models, X_arr)
        Z_scaled = scaler.transform(Z)
        return np.asarray(meta_clf.predict(Z_scaled), dtype=int)

    return predict