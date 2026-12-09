#!/usr/bin/env python
"""Minimal test for interactive verification in v5.7.1 code_exec."""

import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from prompt_methods.mctsv8_vpw_v5_7.code_exec import verify_result_with_model
from omegaconf import OmegaConf


def test_interactive_verification():
    """Test the interactive verification function directly."""

    print("=" * 80)
    print("Testing Interactive Verification in v5.7.1")
    print("=" * 80)
    print()

    # Mock model class for testing
    class MockModel:
        def __init__(self):
            self.call_count = 0

        def get_response(self, messages, n=1, temperature=0.0, continue_final_message=False):
            """Mock response for verification."""
            self.call_count += 1

            # Extract the verification question
            msg = messages[0]["content"] if messages else ""

            print(f"[Verification Call {self.call_count}]")

            # Extract the actual output (after "Your code produced this output:")
            import re
            match = re.search(r"Your code produced this output:\s*(\S+)", msg)
            actual_output = match.group(1) if match else ""

            print(f"Extracted output: '{actual_output}'")
            print()

            # Simulate model judging based on actual output
            response_text = None

            if actual_output == "252/25":
                # Fraction when sum is asked
                if "Find m" in msg or "m + n" in msg or "m+n" in msg:
                    response_text = "NO - output is fraction m/n, not sum m+n"
                else:
                    response_text = "YES"
            elif actual_output == "277":
                # Correct sum
                response_text = "YES"
            elif actual_output == "62":
                # Count result
                response_text = "YES"
            else:
                # Default
                response_text = "YES"

            print(f"Model judgment: {response_text}")
            print()

            return {"response": [response_text]}

    model = MockModel()

    # Test Case 1: Code outputs fraction when sum is asked
    print("-" * 80)
    print("Test Case 1: Code outputs '252/25' but sub-question asks 'Find m+n'")
    print("-" * 80)

    sub_question_1 = "Find m + n, where the distance from school to park is m/n miles (m and n are coprime)"
    result_1 = "252/25"

    is_valid_1, reason_1 = verify_result_with_model(model, sub_question_1, result_1)

    print(f"Result: {'PASS [OK]' if not is_valid_1 else 'FAIL [X]'}")
    print(f"Valid: {is_valid_1}")
    print(f"Reason: {reason_1}")
    print()

    # Test Case 2: Code outputs correct sum
    print("-" * 80)
    print("Test Case 2: Code outputs '277' and sub-question asks 'Find m+n'")
    print("-" * 80)

    sub_question_2 = "Find m + n, where the distance from school to park is m/n miles (m and n are coprime)"
    result_2 = "277"

    is_valid_2, reason_2 = verify_result_with_model(model, sub_question_2, result_2)

    print(f"Result: {'PASS [OK]' if is_valid_2 else 'FAIL [X]'}")
    print(f"Valid: {is_valid_2}")
    print(f"Reason: {reason_2}")
    print()

    # Test Case 3: Normal case (how many)
    print("-" * 80)
    print("Test Case 3: Code outputs '62' and sub-question asks 'How many palindromes'")
    print("-" * 80)

    sub_question_3 = "How many positive integer palindromes with no zeros have digits summing to 13?"
    result_3 = "62"

    is_valid_3, reason_3 = verify_result_with_model(model, sub_question_3, result_3)

    print(f"Result: {'PASS [OK]' if is_valid_3 else 'FAIL [X]'}")
    print(f"Valid: {is_valid_3}")
    print(f"Reason: {reason_3}")
    print()

    # Summary
    print("=" * 80)
    print("Summary:")
    print("=" * 80)
    print(f"Test 1 (should reject '252/25'): {'[OK] PASS' if not is_valid_1 else '[X] FAIL'}")
    print(f"Test 2 (should accept '277'): {'[OK] PASS' if is_valid_2 else '[X] FAIL'}")
    print(f"Test 3 (should accept '62'): {'[OK] PASS' if is_valid_3 else '[X] FAIL'}")
    print(f"Total verification calls: {model.call_count}")
    print()

    all_pass = (not is_valid_1) and is_valid_2 and is_valid_3

    if all_pass:
        print("[OK] All tests PASSED - Interactive verification is working correctly!")
    else:
        print("[X] Some tests FAILED - Check implementation")

    return all_pass


if __name__ == "__main__":
    success = test_interactive_verification()
    sys.exit(0 if success else 1)
