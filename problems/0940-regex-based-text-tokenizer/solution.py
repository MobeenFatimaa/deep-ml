import re

_TOKEN_SPLIT_RE = re.compile(r'(\s+|--|[,.:;?!_"()\'])')


def tokenize_text(text: str) -> list:
    """
    Split raw text into tokens using regex-based splitting on whitespace
    and punctuation. Returns a list of non-empty stripped tokens.
    """
    if not text:
        return []

    tokens = []
    for part in _TOKEN_SPLIT_RE.split(text):
        cleaned = part.strip()
        if cleaned:
            tokens.append(cleaned)
    return tokens