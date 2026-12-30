import numpy as np


def learned_positional_encoding(
    token_embeddings: np.ndarray,
    position_embedding_table: np.ndarray,
    start_pos: int = 0,
) -> np.ndarray:
    """
    Apply learned positional embeddings to token embeddings.

    Args:
        token_embeddings: (batch_size, seq_len, d_model) array of token embeddings
        position_embedding_table: (max_seq_len, d_model) learned positional embedding lookup table
        start_pos: Starting position index (default 0)

    Returns:
        Array of shape (batch_size, seq_len, d_model) with positional information applied
    """
    token_embeddings = np.asarray(token_embeddings)
    position_embedding_table = np.asarray(position_embedding_table)

    if token_embeddings.ndim != 3:
        raise ValueError(f"Expected 3D token_embeddings, got shape {token_embeddings.shape}")
    if position_embedding_table.ndim != 2:
        raise ValueError(
            f"Expected 2D position_embedding_table, got shape {position_embedding_table.shape}"
        )

    _, seq_len, d_model = token_embeddings.shape
    max_seq_len, table_d_model = position_embedding_table.shape

    if d_model != table_d_model:
        raise ValueError(
            f"Embedding dimension mismatch: token d_model={d_model}, table d_model={table_d_model}"
        )

    end_pos = start_pos + seq_len
    if start_pos < 0 or end_pos > max_seq_len:
        raise IndexError(
            f"Position range [{start_pos}, {end_pos}) exceeds table length {max_seq_len}"
        )

    pos_embeddings = position_embedding_table[start_pos:end_pos]
    return token_embeddings + pos_embeddings