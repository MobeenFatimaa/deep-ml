import math
import numpy as np


def _try_parse_finite_float(text: str) -> float | None:
    """Parse text as a finite float, returning None if not a valid finite number."""
    try:
        val = float(text)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def verify_code_execution(
    test_cases: list[dict],
    numeric_tolerance: float = 1e-6,
) -> dict:
    """
    Verify code execution results for a programming benchmark.

    Args:
        test_cases: List of dicts with keys:
            - 'expected': Expected output string
            - 'actual': Actual output string (or None if execution failed)
            - 'status': 'success', 'error', or 'timeout'
        numeric_tolerance: Tolerance for floating-point comparisons

    Returns:
        Dict with keys:
            - 'pass_rate': Proportion of passed tests (float, rounded to 4 decimals)
            - 'error_rate': Proportion of execution errors (float, rounded to 4 decimals)
            - 'passed_count': Number of passed tests (int)
            - 'total_count': Total number of tests (int)
            - 'verdicts': List of 'pass', 'fail', or 'error' for each test
    """
    total_count = len(test_cases)
    if total_count == 0:
        return {
            "pass_rate": 0.0,
            "error_rate": 0.0,
            "passed_count": 0,
            "total_count": 0,
            "verdicts": [],
        }

    verdicts: list[str] = []
    passed_count = 0
    error_count = 0

    for case in test_cases:
        status = case.get("status")
        actual = case.get("actual")
        expected = case.get("expected")

        if status != "success" or actual is None or expected is None:
            verdicts.append("error")
            error_count += 1
            continue

        actual_str = str(actual).strip()
        expected_str = str(expected).strip()

        actual_num = _try_parse_finite_float(actual_str)
        expected_num = _try_parse_finite_float(expected_str)

        if actual_num is not None and expected_num is not None:
            is_match = abs(actual_num - expected_num) <= numeric_tolerance
        else:
            is_match = actual_str == expected_str

        if is_match:
            verdicts.append("pass")
            passed_count += 1
        else:
            verdicts.append("fail")

    pass_rate = float(np.round(passed_count / total_count, 4))
    error_rate = float(np.round(error_count / total_count, 4))

    return {
        "pass_rate": pass_rate,
        "error_rate": error_rate,
        "passed_count": passed_count,
        "total_count": total_count,
        "verdicts": verdicts,
    }


if __name__ == "__main__":
    sample_cases = [
        {"expected": "5", "actual": "5", "status": "success"},
        {"expected": "foo", "actual": "bar", "status": "success"},
        {"expected": "10", "actual": None, "status": "error"},
        {"expected": "3.14159", "actual": " 3.1415901 \n", "status": "success"},
        {"expected": "1", "actual": None, "status": "timeout"},
    ]
    print(verify_code_execution(sample_cases))