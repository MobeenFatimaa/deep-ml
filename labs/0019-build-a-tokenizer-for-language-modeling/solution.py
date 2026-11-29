# --- cell 1 ---
from collections import Counter, defaultdict


def train_tokenizer(corpus: list[str], vocab_size: int):
    """
    Build a frequency-weighted BPE tokenizer from a training corpus for
    downstream bigram language modeling.

    Args:
        corpus: list[str] -- training documents (names like 'emma', 'olivia', ...)
        vocab_size: int   -- maximum vocabulary size

    Returns:
        encode: callable, str -> list[int]
        decode: callable, list[int] -> str
    """
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive.")

    name_counts = Counter(corpus)

    # 1. Initialize base vocabulary from unique corpus characters (deterministic order)
    base_chars = sorted({ch for name in name_counts for ch in name})
    token_to_id: dict[str, int] = {}
    id_to_token: list[str] = []

    for ch in base_chars:
        if len(id_to_token) >= vocab_size:
            break
        token_to_id[ch] = len(id_to_token)
        id_to_token.append(ch)

    # Represent each unique name as a list of token IDs (only for chars in vocab)
    sequences: list[list[int]] = []
    weights: list[int] = []
    for name, freq in name_counts.items():
        seq = [token_to_id[ch] for ch in name if ch in token_to_id]
        if seq:
            sequences.append(seq)
            weights.append(freq)

    # 2. Learn subword merges via BPE
    merge_rank: dict[tuple[int, int], int] = {}

    while len(id_to_token) < vocab_size:
        pair_counts: Counter[tuple[int, int]] = Counter()
        for seq, freq in zip(sequences, weights):
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += freq

        if not pair_counts:
            break

        # Highest frequency first; tie-break deterministically by pair tuple
        best_pair, best_freq = max(
            pair_counts.items(), key=lambda item: (item[1], -item[0][0], -item[0][1])
        )
        if best_freq < 2:
            break

        new_id = len(id_to_token)
        merged_str = id_to_token[best_pair[0]] + id_to_token[best_pair[1]]
        id_to_token.append(merged_str)
        token_to_id[merged_str] = new_id
        merge_rank[best_pair] = new_id

        # Replace non-overlapping occurrences of best_pair across sequences
        a, b = best_pair
        updated_sequences: list[list[int]] = []
        for seq in sequences:
            merged_seq: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    merged_seq.append(new_id)
                    i += 2
                else:
                    merged_seq.append(seq[i])
                    i += 1
            updated_sequences.append(merged_seq)
        sequences = updated_sequences

    def encode(text: str) -> list[int]:
        if not text:
            return []

        # Fallback to raw character if an unseen char appears at inference time
        ids: list[int] = []
        for ch in text:
            if ch in token_to_id:
                ids.append(token_to_id[ch])
            else:
                # Append dynamically only if within vocab_size; otherwise map to closest char
                if len(id_to_token) < vocab_size:
                    new_tok_id = len(id_to_token)
                    id_to_token.append(ch)
                    token_to_id[ch] = new_tok_id
                    ids.append(new_tok_id)
                elif id_to_token:
                    ids.append(0)

        while len(ids) >= 2:
            best_pos_pair: tuple[int, int] | None = None
            best_rank: int | None = None

            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = merge_rank.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos_pair = pair

            if best_pos_pair is None or best_rank is None:
                break

            a, b = best_pos_pair
            next_ids: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    next_ids.append(best_rank)
                    i += 2
                else:
                    next_ids.append(ids[i])
                    i += 1
            ids = next_ids

        return ids

    def decode(ids: list[int]) -> str:
        if not ids:
            return ""
        return "".join(id_to_token[tok_id] for tok_id in ids)

    return encode, decode