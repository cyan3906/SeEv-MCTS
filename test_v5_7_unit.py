"""Quick unit test for v5.7 code_exec improvements.

Tests:
1. check_result_answers_subquestion() validation logic
2. Verify that the enhanced prompts are in place
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from prompt_methods.mctsv8_vpw_v5_7.code_exec import (
    check_result_answers_subquestion,
    CODE_PROMPT,
    RETRY_PROMPT_DETAILED
)


def test_check_result_validation():
    """Test the result validation logic."""
    print("=" * 80)
    print("Testing check_result_answers_subquestion()")
    print("=" * 80)

    test_cases = [
        # (sub_question, result, expected_valid, description)
        (
            "What is m + n?",
            "277",
            True,
            "Direct numeric answer to single value question"
        ),
        (
            "What is m + n?",
            "d=252/25",
            False,
            "Variable assignment instead of computed value"
        ),
        (
            "What is the distance from school to park?",
            "252/25",
            True,
            "Direct numeric answer (fraction)"
        ),
        (
            "What is the distance from school to park?",
            "d=252/25",
            False,
            "Unnecessary variable name in result"
        ),
        (
            "What are the values of m and n?",
            "m=252; n=25",
            True,
            "Multiple values question allows variable assignments"
        ),
        (
            "Find m and n",
            "m=252; n=25",
            True,
            "Multiple values question (alternative phrasing)"
        ),
        (
            "What is the value of x?",
            "N/A",
            False,
            "N/A for numeric question should fail"
        ),
        (
            "Explain the relationship between x and y",
            "N/A",
            True,
            "N/A is valid for non-numeric question"
        ),
        (
            "What is the sum?",
            "The answer is 42",
            True,
            "Contains number even with extra text"
        ),
        (
            "What is the sum?",
            "No solution exists",
            False,
            "No numeric value in result"
        ),
    ]

    passed = 0
    failed = 0

    for sub_q, result, expected_valid, description in test_cases:
        is_valid, reason = check_result_answers_subquestion(sub_q, result)

        status = "[PASS]" if is_valid == expected_valid else "[FAIL]"
        if is_valid == expected_valid:
            passed += 1
        else:
            failed += 1

        print(f"\n{status}: {description}")
        print(f"  Sub-question: {sub_q}")
        print(f"  Result: {result}")
        print(f"  Expected valid: {expected_valid}, Got: {is_valid}")
        if reason:
            print(f"  Reason: {reason}")

    print(f"\n{'=' * 80}")
    print(f"Test Results: {passed} passed, {failed} failed")
    print(f"{'=' * 80}\n")

    return failed == 0


def test_prompts_updated():
    """Verify that the enhanced prompts are in place."""
    print("=" * 80)
    print("Verifying Enhanced Prompts")
    print("=" * 80)

    # Check CODE_PROMPT contains key improvements
    checks = [
        ("CRITICAL: Your Python program must DIRECTLY ANSWER" in CODE_PROMPT,
         "CODE_PROMPT contains 'CRITICAL' emphasis"),
        ("Do NOT include variable names unless" in CODE_PROMPT,
         "CODE_PROMPT warns against unnecessary variable names"),
        ("Examples:" in CODE_PROMPT,
         "CODE_PROMPT includes examples"),
        ('Sub-question: "What is m + n?" → RESULT: 277' in CODE_PROMPT,
         "CODE_PROMPT has correct output example"),
    ]

    # Check RETRY_PROMPT_DETAILED exists and has correct format
    retry_checks = [
        ("Sub-question: {sub_question}" in RETRY_PROMPT_DETAILED,
         "RETRY_PROMPT_DETAILED includes sub_question placeholder"),
        ("Your result was: {actual_result}" in RETRY_PROMPT_DETAILED,
         "RETRY_PROMPT_DETAILED includes actual_result placeholder"),
        ("Problem: {reason}" in RETRY_PROMPT_DETAILED,
         "RETRY_PROMPT_DETAILED includes reason placeholder"),
    ]

    all_checks = checks + retry_checks
    passed = sum(1 for check, _ in all_checks if check)
    failed = len(all_checks) - passed

    for check, description in all_checks:
        status = "[PASS]" if check else "[FAIL]"
        print(f"{status}: {description}")

    print(f"\n{'=' * 80}")
    print(f"Prompt Verification: {passed} passed, {failed} failed")
    print(f"{'=' * 80}\n")

    return failed == 0


def main():
    print("\n" + "=" * 80)
    print("v5.7 Code Execution Unit Tests")
    print("=" * 80 + "\n")

    test1_pass = test_check_result_validation()
    test2_pass = test_prompts_updated()

    print("=" * 80)
    if test1_pass and test2_pass:
        print("[SUCCESS] ALL TESTS PASSED")
        print("v5.7 improvements are correctly implemented!")
    else:
        print("[FAILURE] SOME TESTS FAILED")
        print("Please review the failed tests above.")
    print("=" * 80)

    return 0 if (test1_pass and test2_pass) else 1


if __name__ == "__main__":
    sys.exit(main())
