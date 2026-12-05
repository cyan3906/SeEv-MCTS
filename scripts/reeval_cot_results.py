"""Re-evaluate CoT results with improved answer extraction.

Usage:
    python scripts/reeval_cot_results.py newoutputs/math500_level5_cot_qwen30b
"""
import argparse
import json
import re
from pathlib import Path


def normalize_answer(s):
    """Normalize answer for comparison."""
    if s is None:
        return None
    s = str(s)
    # Remove LaTeX formatting
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\,", "", s)
    s = re.sub(r"\\ ", " ", s)
    # Remove whitespace, dollar signs, braces
    s = s.replace("$", "").replace(" ", "").replace(",", "")
    s = s.replace("\\", "").replace("{", "").replace("}", "")
    return s.strip().lower()


def extract_answer_improved(response_text):
    """Extract final answer with improved logic."""
    if not response_text:
        return None

    # Priority 1: Look for \boxed{...}
    boxed_pattern = r"\\boxed\{([^}]+)\}"
    matches = re.findall(boxed_pattern, response_text)
    if matches:
        # Return the last boxed answer
        return matches[-1].strip()

    # Priority 2: Look for explicit "Final Answer:" section
    final_answer_patterns = [
        r"Final Answer:\s*\$?\$?([^\n$]+)\$?\$?",
        r"### ✅ Final Answer:\s*\$?\$?([^\n$]+)\$?\$?",
        r"Answer:\s*\$?\$?([^\n$]+)\$?\$?",
    ]

    for pattern in final_answer_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            answer = match.group(1).strip()
            # Clean up markdown and extra formatting
            answer = re.sub(r"^\*+", "", answer)
            answer = re.sub(r"\*+$", "", answer)
            return answer

    # Priority 3: Look for "Therefore" or "Thus" with math expression
    conclusion_pattern = r"(?:Therefore|Thus|So|Hence),?\s+(?:the answer is\s+)?[\$]?([^\n\.]+)"
    match = re.search(conclusion_pattern, response_text, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Priority 4: Look for last mathematical expression in $$...$$ or $...$
    math_expressions = re.findall(r"\$\$([^\$]+)\$\$|\$([^\$]+)\$", response_text)
    if math_expressions:
        # Flatten and get last non-empty
        for expr_pair in reversed(math_expressions):
            for expr in expr_pair:
                if expr and expr.strip():
                    return expr.strip()

    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-evaluate CoT results")
    parser.add_argument("output_dir", help="Output directory containing results.jsonl")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    results_path = output_dir / "results.jsonl"

    if not results_path.exists():
        print(f"Error: {results_path} not found")
        exit(1)

    print(f"Re-evaluating results from: {output_dir}")
    print("="*70)

    # Read all results
    rows = []
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))

    print(f"Total results: {len(rows)}")

    # Re-evaluate each result
    corrected = 0
    still_wrong = 0
    already_correct = 0

    new_rows = []
    for row in rows:
        old_pred = row.get("pred")
        old_correct = row.get("correct", False)

        # Extract answer from full_cot
        full_cot = row.get("full_cot", "")
        new_pred = extract_answer_improved(full_cot)

        # Normalize and compare
        pred_norm = normalize_answer(new_pred)
        gold_norm = normalize_answer(row["gold"])
        new_correct = pred_norm == gold_norm if pred_norm and gold_norm else False

        # Update row
        row["pred"] = new_pred
        row["correct"] = new_correct
        new_rows.append(row)

        # Track changes
        if old_correct and new_correct:
            already_correct += 1
        elif not old_correct and new_correct:
            corrected += 1
            print(f"[OK] Corrected {row['id']}: {new_pred} == {row['gold']}")
        else:
            still_wrong += 1
            if new_pred != old_pred:
                print(f"[X] Still wrong {row['id']}: pred={new_pred}, gold={row['gold']}")

    # Write updated results
    backup_path = output_dir / "results_original.jsonl"
    results_path.rename(backup_path)
    print(f"\nOriginal results backed up to: {backup_path}")

    with open(results_path, 'w', encoding='utf-8') as f:
        for row in new_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Update summary
    correct_count = sum(1 for r in new_rows if r.get("correct"))
    errors = sum(1 for r in new_rows if r.get("error"))

    summary_path = output_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["correct"] = correct_count
    summary["accuracy"] = correct_count / len(new_rows) if new_rows else 0
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print summary
    print("\n" + "="*70)
    print("Re-evaluation Summary:")
    print(f"  Total: {len(new_rows)}")
    print(f"  Already correct: {already_correct}")
    print(f"  Newly corrected: {corrected}")
    print(f"  Still wrong: {still_wrong}")
    print(f"  Errors: {errors}")
    print(f"  Final accuracy: {correct_count}/{len(new_rows)} ({100*correct_count/len(new_rows):.1f}%)")
    print("="*70)
    print(f"Updated results saved to: {results_path}")
