#!/usr/bin/env python
"""Test v5.7.1 with interactive verification on a single problem."""

import sys
import os
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from scripts.run_v5_7_aime2026 import run_single_problem

def main():
    # Test on problem 1 (the m+n problem where code often outputs 252/25 instead of 277)
    problem_id = 1

    output_dir = Path("newoutputs/v5_7_interactive_test")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=" * 80)
    print(f"Testing v5.7.1 (Interactive Verification) on AIME 2026 Problem {problem_id}")
    print(f"=" * 80)
    print()
    print("Expected behavior:")
    print("- If code outputs '252/25' (m/n), model verification should detect it's wrong")
    print("- Model should say NO because sub-question likely asks 'Find m+n'")
    print("- Code should retry with feedback")
    print("- Hopefully output '277' on retry")
    print()

    result = run_single_problem(
        problem_id=problem_id,
        model_name="xop3qwen30b",
        rollouts=6,
        output_dir=str(output_dir),
        config_overrides={
            "prompt_method": "mctsv8_vpw_v5_7",
            "prompt_method.mcts_rollouts": 6,
        }
    )

    print()
    print("=" * 80)
    print("Test Result:")
    print("=" * 80)
    print(f"Gold answer: {result.get('gold', 'N/A')}")
    print(f"Predicted: {result.get('pred', 'N/A')}")
    print(f"Correct: {result.get('correct', False)}")
    print(f"Time: {result.get('seconds', 0):.1f}s")
    print(f"Requests: {result.get('requests', 0)}")
    print()

    # Check terminal answers for code answers
    terminal_answers = result.get('terminal_answers', [])
    code_answers = [ans for ans in terminal_answers if 'Computed with Python:' in ans]

    if code_answers:
        print(f"Code answers found: {len(code_answers)}/{len(terminal_answers)}")
        print()
        print("Code answers:")
        for i, ans in enumerate(code_answers[:5], 1):
            print(f"  {i}. {ans[:150]}...")
    else:
        print("No code answers found in terminal answers")

    print()
    print(f"Full result saved to: {output_dir}")

    return result

if __name__ == "__main__":
    main()
