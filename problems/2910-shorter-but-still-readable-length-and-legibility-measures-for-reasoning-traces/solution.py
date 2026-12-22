def _token_to_word(token):
    """Lowercase token and strip leading/trailing chars outside [a-z0-9]; return None if empty."""
    lowered = token.lower()
    start = 0
    end = len(lowered)
    while start < end and not lowered[start].isalnum():
        start += 1
    while end > start and not lowered[end - 1].isalnum():
        end -= 1
    # Ensure ASCII-only alnum matching [a-z0-9]
    word = lowered[start:end]
    if not word:
        return None
    # Note: str.isalnum() can match non-ASCII letters/digits; filter if needed
    start_a = 0
    end_a = len(word)
    while start_a < end_a and not ("a" <= word[start_a] <= "z" or "0" <= word[start_a] <= "9"):
        start_a += 1
    while end_a > start_a and not ("a" <= word[end_a - 1] <= "z" or "0" <= word[end_a - 1] <= "9"):
        end_a -= 1
    word = word[start_a:end_a]
    return word if word else None


def trace_metrics(text, dictionary, indicators):
    """Dict with tokens, words_per_sentence, dict_fraction and indicators for one trace."""
    tokens = text.split()
    n_tokens = len(tokens)

    dict_set = set(dictionary)
    indicator_set = set(indicators)

    words = []
    sentences = 0
    current_sentence_words = 0

    for tok in tokens:
        word = _token_to_word(tok)
        if word is not None:
            words.append(word)
            current_sentence_words += 1

        if tok[-1] in (".", "?", "!"):
            if current_sentence_words > 0:
                sentences += 1
                current_sentence_words = 0

    if current_sentence_words > 0:
        sentences += 1

    n_words = len(words)
    words_per_sentence = (n_words / sentences) if sentences > 0 else 0.0
    dict_fraction = (
        sum(1 for w in words if w in dict_set) / n_words if n_words > 0 else 0.0
    )
    indicator_count = sum(1 for w in words if w in indicator_set)

    return {
        "tokens": n_tokens,
        "words_per_sentence": words_per_sentence,
        "dict_fraction": dict_fraction,
        "indicators": indicator_count,
    }


def condition_summary(traces, dictionary, indicators):
    """Mean of the four per-trace measures over a list of traces, rounded to 4 decimals."""
    if not traces:
        raise ValueError("traces must be non-empty")

    metrics = [trace_metrics(t, dictionary, indicators) for t in traces]
    n = len(metrics)

    return {
        key: round(sum(m[key] for m in metrics) / n, 4)
        for key in ("tokens", "words_per_sentence", "dict_fraction", "indicators")
    }


def compare_conditions(base, new, dictionary, indicators, tol):
    """Compression of mean tokens and a changed flag for each of the three other measures."""
    if not base or not new:
        raise ValueError("base and new must both be non-empty")

    base_metrics = [trace_metrics(t, dictionary, indicators) for t in base]
    new_metrics = [trace_metrics(t, dictionary, indicators) for t in new]

    base_means = {
        key: sum(m[key] for m in base_metrics) / len(base_metrics)
        for key in ("tokens", "words_per_sentence", "dict_fraction", "indicators")
    }
    new_means = {
        key: sum(m[key] for m in new_metrics) / len(new_metrics)
        for key in ("tokens", "words_per_sentence", "dict_fraction", "indicators")
    }

    if new_means["tokens"] == 0:
        raise ValueError("mean token count of new must be non-zero")

    compression = round(base_means["tokens"] / new_means["tokens"], 4)

    flags = {
        key: abs(base_means[key] - new_means[key]) > tol[key]
        for key in ("words_per_sentence", "dict_fraction", "indicators")
    }

    return {"compression": compression, "changed": flags}