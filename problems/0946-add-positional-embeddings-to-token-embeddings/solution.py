import numpy as np


def add_positional_embeddings(
    token_embeddings: np.ndarray, pos_embedding_matrix: np.ndarray
) -> np.ndarray:
    """Add absolute positional embeddings to token embeddings."""
    seq_len = token_embeddings.shape[1]
    pos_slice = pos_embedding_matrix[:seq_len]
    return token_embeddings + pos_slice