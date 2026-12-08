#!/usr/bin/env python3
"""清理重复的results.jsonl，只保留每个ID的第一次出现"""

import json
from pathlib import Path

results_file = Path("newoutputs/aime2026_mctsv8_a_qwen30b_r6/results.jsonl")
backup_file = Path("newoutputs/aime2026_mctsv8_a_qwen30b_r6/results.jsonl.backup")

# Backup original
backup_file.write_bytes(results_file.read_bytes())
print(f"[OK] Backup created: {backup_file}")

# Load all results
rows = []
for line in results_file.read_text(encoding='utf-8').splitlines():
    if line.strip():
        rows.append(json.loads(line))

print(f"Total records: {len(rows)}")

# Keep only first occurrence of each ID
seen_ids = set()
unique_rows = []
for row in rows:
    if row['id'] not in seen_ids:
        seen_ids.add(row['id'])
        unique_rows.append(row)

print(f"Unique records: {len(unique_rows)}")
print(f"Duplicates removed: {len(rows) - len(unique_rows)}")

# Write deduplicated results
with open(results_file, 'w', encoding='utf-8') as f:
    for row in unique_rows:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')

print(f"[OK] Cleaned results written to: {results_file}")
print(f"\nRemaining IDs: {sorted(seen_ids)}")
print(f"To restore backup: mv {backup_file} {results_file}")
