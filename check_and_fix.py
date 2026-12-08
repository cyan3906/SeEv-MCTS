#!/usr/bin/env python3
"""Fix corrupted line and check for missing ID 29"""

import json
from pathlib import Path

results_file = Path("newoutputs/aime2026_mctsv8_a_qwen30b_r6/results.jsonl")

valid_rows = []
print("Reading and validating results...")

with open(results_file, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            print(f"Line {i}: Empty, skipping")
            continue
        try:
            row = json.loads(line)
            valid_rows.append(row)
        except json.JSONDecodeError as e:
            print(f"Line {i}: CORRUPTED - {str(e)[:100]}")
            print(f"Content preview: {line[:200]}")

print(f"\nValid records: {len(valid_rows)}")

# Check IDs
ids = sorted([r['id'] for r in valid_rows])
all_ids = set(range(1, 31))
completed_ids = set(ids)
missing_ids = all_ids - completed_ids

print(f"Completed IDs: {ids}")
print(f"Missing IDs: {sorted(missing_ids)}")

# Write cleaned file
if len(valid_rows) < 30:
    output_file = Path("newoutputs/aime2026_mctsv8_a_qwen30b_r6/results_cleaned.jsonl")
    with open(output_file, 'w', encoding='utf-8') as f:
        for row in valid_rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f"\nCleaned file written: {output_file}")
    print(f"Need to rerun IDs: {sorted(missing_ids)}")
