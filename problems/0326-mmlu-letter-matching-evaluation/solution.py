import re


def _extract_choice_letter(raw_output: str) -> str | None:
    """
    Extract an MMLU choice letter (A-D) using priority rules 1 through 4.
    Returns uppercase 'A', 'B', 'C', or 'D', or None if invalid.
    """
    if not isinstance(raw_output, str):
        return None

    text = raw_output.strip()
    if not text:
        return None

    # Rule 1: The whole text is a single letter A-D.
    if re.fullmatch(r"[A-Da-d]", text):
        return text.upper()

    # Rule 2: The whole text is one letter with optional wrapping punctuation, e.g. (A), A., A).
    wrapped_match = re.fullmatch(r"[\s\(\[\{\"'`]*([A-Da-d])[\s\)\]\}\.,:;!?\"'`]*", text)
    if wrapped_match:
        return wrapped_match.group(1).upper()

    # Rule 3: Contains 'answer' or 'choice' followed by optional colon/whitespace,
    # optional 'is', optional '(', a letter A-D not immediately followed by another letter.
    cue_match = re.search(
        r"\b(?:answer|choice)\b[\s:]*?(?:\bis\b[\s:]*?)?\(?([A-Da-d])(?![A-Za-z])",
        text,
        flags=re.IGNORECASE,
    )
    if cue_match:
        return cue_match.group(1).upper()

    # Rule 4: Otherwise, the first character of the text, if it is A-D.
    if re.match(r"^[A-Da-d]", text):
        return text[0].upper()

    return None


def mmlu_letter_matching(
    model_outputs: list[str],
    ground_truth: list[str],
    subjects: list[str],
) -> dict:
    """
    Evaluate MMLU predictions using letter-matching.

    Args:
        model_outputs: List of model generated responses
        ground_truth: List of correct answer letters (A, B, C, or D)
        subjects: List of subject names for each question

    Returns:
        Dictionary with evaluation metrics
    """
    total_questions = len(model_outputs)
    if total_questions == 0:
        return {
            "overall_accuracy": 0.0,
            "subject_accuracy": {},
            "valid_response_rate": 0.0,
            "total_correct": 0,
            "total_questions": 0,
        }

    total_correct = 0
    valid_responses = 0
    subject_correct: dict[str, int] = {}
    subject_total: dict[str, int] = {}

    for output, gt, subject in zip(model_outputs, ground_truth, subjects):
        extracted = _extract_choice_letter(output)
        if extracted is not None:
            valid_responses += 1

        gt_letter = gt.strip().upper() if isinstance(gt, str) else ""
        is_correct = extracted is not None and extracted == gt_letter

        subject_total[subject] = subject_total.get(subject, 0) + 1
        if subject not in subject_correct:
            subject_correct[subject] = 0

        if is_correct:
            total_correct += 1
            subject_correct[subject] += 1

    overall_accuracy = round(total_correct / total_questions, 4)
    valid_response_rate = round(valid_responses / total_questions, 4)
    subject_accuracy = {
        subj: round(subject_correct[subj] / subject_total[subj], 4)
        for subj in sorted(subject_total)
    }

    return {
        "overall_accuracy": overall_accuracy,
        "subject_accuracy": subject_accuracy,
        "valid_response_rate": valid_response_rate,
        "total_correct": total_correct,
        "total_questions": total_questions,
    }


if __name__ == "__main__":
    sample_outputs = ["A", "C", "(B)", "The answer is D"]
    sample_gt = ["A", "B", "B", "D"]
    sample_subjects = ["math", "math", "history", "history"]
    print(mmlu_letter_matching(sample_outputs, sample_gt, sample_subjects))