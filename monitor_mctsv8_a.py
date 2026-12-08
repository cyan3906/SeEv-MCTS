#!/usr/bin/env python3
"""Monitor mctsv8_a AIME2026 experiment progress."""

import json
import time
from pathlib import Path

output_dir = Path("newoutputs/aime2026_mctsv8_a_qwen30b_r6")
results_file = output_dir / "results.jsonl"

print("=" * 70)
print("Monitoring mctsv8_a on AIME2026")
print("=" * 70)
print(f"Output: {output_dir}")
print(f"Results: {results_file}")
print()

if not output_dir.exists():
    print("Output directory not found. Experiment may not have started yet.")
    exit(0)

if not results_file.exists():
    print("No results yet. Waiting for first completion...")
    print("\nNote: Based on historical data, single question takes ~25 minutes")
    print("Expected total time: 12-15 hours for 30 questions")
    exit(0)

# Load results
rows = []
for line in results_file.read_text(encoding="utf-8").splitlines():
    if line.strip():
        rows.append(json.loads(line))

if not rows:
    print("Results file exists but empty.")
    exit(0)

# Calculate stats
total = 30
completed = len(rows)
errors = sum(1 for r in rows if r.get("error"))
correct = sum(1 for r in rows if r.get("correct"))
answered = completed - errors

print(f"Progress: {completed}/{total} questions completed ({completed/total*100:.1f}%)")
print(f"  - Answered: {answered}")
print(f"  - Correct: {correct}")
print(f"  - Errors: {errors}")

if answered > 0:
    accuracy = correct / answered * 100
    print(f"  - Accuracy: {accuracy:.1f}% ({correct}/{answered})")

print()

# Timing stats
total_time = sum(r.get("seconds", 0) for r in rows)
avg_time = total_time / completed if completed > 0 else 0
remaining = total - completed
estimated_remaining = avg_time * remaining / 60  # minutes

print(f"Time Stats:")
print(f"  - Total time so far: {total_time/60:.1f} minutes")
print(f"  - Average per question: {avg_time/60:.1f} minutes")
print(f"  - Estimated remaining: {estimated_remaining:.1f} minutes ({estimated_remaining/60:.1f} hours)")

# Token stats
total_requests = sum(r.get("requests", 0) for r in rows)
total_prompt_tokens = sum(r.get("prompt_tokens", 0) for r in rows)
total_completion_tokens = sum(r.get("completion_tokens", 0) for r in rows)

print()
print(f"Token Stats:")
print(f"  - Total requests: {total_requests:,}")
print(f"  - Prompt tokens: {total_prompt_tokens:,}")
print(f"  - Completion tokens: {total_completion_tokens:,}")
print(f"  - Avg requests/question: {total_requests/completed:.0f}")

# Latest results
print()
print("=" * 70)
print("Latest 3 Results:")
print("=" * 70)
for row in rows[-3:]:
    status = "ERR" if row.get("error") else ("✓" if row.get("correct") else "✗")
    print(f"[{status}] ID={row['id']} pred={row.get('pred', 'N/A')!r} "
          f"gold={row['gold']!r} time={row.get('seconds', 0)/60:.1f}min "
          f"req={row.get('requests', 0)}")

print()
print("=" * 70)
print(f"Monitor again: python monitor_mctsv8_a.py")
print("=" * 70)
