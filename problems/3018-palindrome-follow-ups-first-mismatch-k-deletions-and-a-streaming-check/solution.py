MOD = (1 << 61) - 1
BASE = 1_000_000_007


def _clean_with_origins(s):
    cleaned = []
    origins = []
    for idx, ch in enumerate(s):
        if ch.isalnum():
            for c in ch.casefold():
                cleaned.append(c)
                origins.append(idx)
    return cleaned, origins


def _min_deletions_to_palindrome(cleaned):
    m = len(cleaned)
    if m <= 1:
        return 0

    # dp[i] stores min deletions for substring cleaned[i : i + length]
    prev2 = [0] * m          # length - 2
    prev1 = [0] * m          # length - 1

    for length in range(2, m + 1):
        curr = [0] * (m - length + 1)
        for i in range(m - length + 1):
            j = i + length - 1
            if cleaned[i] == cleaned[j]:
                curr[i] = prev2[i + 1]
            else:
                curr[i] = 1 + min(prev1[i], prev1[i + 1])
        prev2 = prev1
        prev1 = curr

    return prev1[0]


def palindrome_checks(s, k):
    """Return {"is_palindrome", "first_mismatch", "min_deletions", "within_k"} for the cleaned s."""
    cleaned, origins = _clean_with_origins(s)
    m = len(cleaned)

    first_mismatch = None
    left, right = 0, m - 1
    while left < right:
        if cleaned[left] != cleaned[right]:
            first_mismatch = (origins[left], origins[right])
            break
        left += 1
        right -= 1

    is_palindrome = first_mismatch is None
    min_deletions = _min_deletions_to_palindrome(cleaned)

    return {
        "is_palindrome": is_palindrome,
        "first_mismatch": first_mismatch,
        "min_deletions": min_deletions,
        "within_k": min_deletions <= k,
    }


class PalindromeStream:
    """Answers after every pushed character whether the cleaned text so far is a palindrome."""

    def __init__(self):
        self.forward = 0
        self.backward = 0
        self.power = 1

    def push(self, ch):
        if ch.isalnum():
            for c in ch.casefold():
                x = ord(c)
                self.forward = (self.forward * BASE + x) % MOD
                self.backward = (self.backward + x * self.power) % MOD
                self.power = (self.power * BASE) % MOD
        return self.forward == self.backward

    def hashes(self):
        return (self.forward, self.backward)