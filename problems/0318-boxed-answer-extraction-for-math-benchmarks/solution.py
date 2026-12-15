def extract_boxed_answer(response: str) -> str:
    """
    Extract the answer from within \\boxed{...} in a model response.

    Args:
        response: The model's text response containing a boxed answer

    Returns:
        The content inside the last \\boxed{}, or empty string if not found
    """
    if not response:
        return ""

    marker = "\\boxed{"
    marker_len = len(marker)
    search_end = len(response)

    while search_end > 0:
        start_idx = response.rfind(marker, 0, search_end)
        if start_idx == -1:
            break

        content_start = start_idx + marker_len
        depth = 1

        for i in range(content_start, len(response)):
            char = response[i]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return response[content_start:i]

        search_end = start_idx

    return ""