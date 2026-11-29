import re

_SPLIT_PATTERN = re.compile(r'([,.:;?_!"()\']|--|\s)')
_PUNCT_SPACE_PATTERN = re.compile(r'\s+([,.?!"()\'])')


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    if not text:
        return []

    ids: list[int] = []
    for part in _SPLIT_PATTERN.split(text):
        token = part.strip()
        if token:
            ids.append(vocab[token])
    return ids


def decode(ids: list[int], vocab: dict[str, int]) -> str:
    if not ids:
        return ""

    inv_vocab = {idx: token for token, idx in vocab.items()}
    raw_text = " ".join(inv_vocab[token_id] for token_id in ids)
    return _PUNCT_SPACE_PATTERN.sub(r"\1", raw_text)