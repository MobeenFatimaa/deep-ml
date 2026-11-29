def bpe_decode(ids: list[int], vocab: dict[int, str]) -> str:
    """
    Args:
        ids: list[int] - token IDs to decode
        vocab: dict[int, str] - mapping from token ID to token string
    Returns:
        str - the decoded text
    """
    if not ids:
        return ""

    parts: list[str] = []
    for token_id in ids:
        token = vocab[token_id]
        if token.startswith("G"):
            parts.append(" " + token[1:])
        else:
            parts.append(token)

    return "".join(parts)