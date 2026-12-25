def speculative_edit(model, prompt, original, k, max_new_tokens, eos, window=4):
    """Greedy-decode a rewrite, drafting from the original text; return the tokens and the call counts."""
    if max_new_tokens <= 0:
        return {"tokens": [], "model_calls": 0, "copied": 0}

    out = []
    ptr = 0
    model_calls = 0
    copied = 0
    orig_len = len(original)

    while len(out) < max_new_tokens:
        draft = original[ptr : ptr + k]
        inp = list(prompt) + out + list(draft)
        preds = model(inp)
        model_calls += 1

        base_idx = len(prompt) + len(out) - 1
        last_token = None
        done = False

        for j in range(len(draft) + 1):
            g = preds[base_idx + j]

            if g == eos:
                done = True
                break

            out.append(g)
            last_token = g

            matched = j < len(draft) and g == draft[j]
            if matched:
                copied += 1
                ptr += 1

            if len(out) >= max_new_tokens:
                done = True
                break

            if not matched:
                break

        if done:
            break

        # Re-align pointer after the round's final token.
        limit = min(ptr + window, orig_len)
        for q in range(ptr, limit):
            if original[q] == last_token:
                ptr = q + 1
                break

    return {"tokens": out, "model_calls": model_calls, "copied": copied}