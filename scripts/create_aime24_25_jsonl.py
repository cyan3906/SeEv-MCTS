#!/usr/bin/env python
"""
Create consolidated JSONL file for AIME24_25 dataset
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
info_dir = ROOT / "data" / "AIME24_25" / "info"
output_file = ROOT / "data" / "AIME24_25" / "aime24_25.jsonl"

# Collect all JSON files
json_files = sorted(info_dir.glob("*.json"))

print(f"Found {len(json_files)} JSON files")

records = []
for json_file in json_files:
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Extract ID from filename (e.g., aime24_60 or aime25_0)
    filename = json_file.stem  # e.g., "aime24_60"
    parts = filename.split('_')
    year_suffix = parts[0]  # "aime24" or "aime25"
    num = int(parts[1])  # 60, 0, etc.

    # Create a unique ID: for aime24_X use 100+X, for aime25_X use X
    # This keeps them sequential and unique
    if year_suffix == "aime24":
        problem_id = num  # 60-89
    else:  # aime25
        problem_id = 100 + num  # 100-129

    record = {
        "problem": data["problem"],
        "answer": data["answer"],
        "id": problem_id,
        "year": data.get("year", year_suffix.replace("aime", "")),
        "url": data.get("url", "")
    }
    records.append(record)

# Sort by ID
records.sort(key=lambda x: x["id"])

# Write JSONL file
with open(output_file, 'w', encoding='utf-8') as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')

print(f"Created {output_file}")
print(f"Total problems: {len(records)}")
print(f"ID range: {records[0]['id']} to {records[-1]['id']}")
