import math
import re


def _normalize_expression(expr: str) -> str:
    """Normalize common mathematical expression strings for safe evaluation."""
    s = expr.strip()
    if not s:
        raise ValueError("Empty expression")

    # Remove commas used as thousands separators in numbers, e.g. "1,000" -> "1000"
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)

    # Replace Unicode pi with 'pi' and normalize case for 'pi' and 'sqrt'
    s = s.replace("π", "pi")
    s = re.sub(r"\bpi\b", "pi", s, flags=re.IGNORECASE)
    s = re.sub(r"\bsqrt\b", "sqrt", s, flags=re.IGNORECASE)

    # Convert caret exponentiation to Python power operator
    s = s.replace("^", "**")

    # Handle implicit multiplication:
    # - number or ')' followed by 'pi', 'sqrt(', or '(' -> insert '*'
    # - 'pi' followed by number, 'sqrt(', or '(' -> insert '*'
    s = re.sub(r"(\d|\))\s*(?=(?:pi\b|sqrt\(|\())", r"\1*", s)
    s = re.sub(r"\b(pi)\s*(?=(?:\d|sqrt\(|\())", r"\1*", s)

    # Reject anything outside safe characters after normalization
    # Allowed: digits, decimal points, whitespace, basic math operators, parentheses, letters
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/().\s]+", s):
        raise ValueError(f"Disallowed characters in expression: {expr!r}")

    return s


def _eval_numeric(expr: str) -> float:
    """Safely evaluate a normalized math expression to a real float."""
    normalized = _normalize_expression(expr)

    allowed_names = {
        "sqrt": math.sqrt,
        "pi": math.pi,
    }

    value = eval(normalized, {"__builtins__": {}}, allowed_names)

    # Reject booleans (since isinstance(True, int) is True) or complex numbers
    if isinstance(value, (bool, complex)) or not isinstance(value, (int, float)):
        raise ValueError(f"Non-real numeric result: {value!r}")

    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite result: {result!r}")

    return result


def verify_math_answer(predicted: str, ground_truth: str, tolerance: float = 1e-6) -> bool:
    """
    Verify if two mathematical answers are equivalent.

    Args:
        predicted: The predicted answer string
        ground_truth: The ground truth answer string
        tolerance: Numerical tolerance for comparison

    Returns:
        True if answers are equivalent, False otherwise
    """
    if not isinstance(predicted, str) or not isinstance(ground_truth, str):
        return False

    # 1. Direct string equality (after stripping outer whitespace)
    if predicted.strip() == ground_truth.strip():
        return True

    # 2. Numeric expression evaluation and tolerance comparison
    try:
        pred_val = _eval_numeric(predicted)
        gt_val = _eval_numeric(ground_truth)
    except (SyntaxError, NameError, ZeroDivisionError, ValueError, TypeError, OverflowError):
        return False

    return abs(pred_val - gt_val) <= tolerance


if __name__ == "__main__":
    test_cases = [
        ("1/2", "0.5", True),
        ("sqrt(4)", "2", True),
        ("pi", "3.141592653589793", True),
        ("2*pi", "6.2831853", True),
        ("2pi", "6.2831853", True),
        ("sqrt(2)^2", "2", True),
        ("1/3", "0.33", False),
        ("x + 1", "x + 2", False),
        ("abc", "abc", True),
        ("abc", "def", False),
    ]

    for pred, gt, expected in test_cases:
        actual = verify_math_answer(pred, gt)
        print(f"pred={pred!r}, gt={gt!r} -> {actual} (expected {expected})")