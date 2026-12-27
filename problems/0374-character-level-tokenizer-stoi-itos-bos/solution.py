class CharTokenizer:
    def __init__(self, text: str):
        """
        Build a character-level tokenizer from the input text.
        
        Args:
            text: A string used to build the vocabulary.
        """
        special_tokens = ['<BOS>', '<EOS>']
        unique_chars = sorted(set(text))
        tokens = special_tokens + unique_chars

        self.stoi = {token: idx for idx, token in enumerate(tokens)}
        self.itos = {idx: token for idx, token in enumerate(tokens)}
        self.vocab_size = len(tokens)

    def encode(self, text: str) -> list:
        """
        Encode a string into a list of token indices.
        
        Args:
            text: The string to encode.
        Returns:
            List of integer indices.
        """
        return [self.stoi['<BOS>']] + [self.stoi[ch] for ch in text] + [self.stoi['<EOS>']]

    def decode(self, indices: list) -> str:
        """
        Decode a list of token indices back into a string.
        
        Args:
            indices: List of integer indices.
        Returns:
            Decoded string.
        """
        return ''.join(self.itos[idx] for idx in indices)
