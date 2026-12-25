class _TrieNode:
    __slots__ = ("children", "token_id")

    def __init__(self):
        self.children = {}
        self.token_id = None


class TrieTokenizer:
    """Greedy longest-match tokenizer over a character trie with a per-character fallback."""

    def __init__(self, vocab):
        self.root = _TrieNode()
        self.node_count = 1
        self.max_len = 0
        self.id_to_token = {}

        for token, token_id in vocab.items():
            self.add_token(token, token_id)

    def add_token(self, token, token_id):
        node = self.root
        for ch in token:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                node.children[ch] = nxt
                self.node_count += 1
            node = nxt

        node.token_id = token_id
        self.id_to_token[token_id] = token
        if len(token) > self.max_len:
            self.max_len = len(token)

    def num_nodes(self):
        return self.node_count

    def encode(self, text):
        n = len(text)
        if n == 0:
            return []

        ids = []
        i = 0
        max_len = self.max_len

        while i < n:
            node = self.root
            best_id = None
            best_end = i
            limit = min(n, i + max_len)

            for j in range(i, limit):
                nxt = node.children.get(text[j])
                if nxt is None:
                    break
                node = nxt
                if node.token_id is not None:
                    best_id = node.token_id
                    best_end = j + 1

            if best_id is not None:
                ids.append(best_id)
                i = best_end
            else:
                ch = text[i]
                ids.append(-1 - ord(ch))
                i += 1

        return ids

    def decode(self, ids):
        parts = []
        for token_id in ids:
            if token_id >= 0:
                parts.append(self.id_to_token[token_id])
            else:
                parts.append(chr(-1 - token_id))
        return "".join(parts)