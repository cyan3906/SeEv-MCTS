"""Print how many problems in a generation.json have a usable response.

Usage: python -I scripts/count_done.py <generation.json>
Prints 0 when the file does not exist yet. Used by the watchdog to decide whether to restart.
"""
import json
import os
import sys

FAILED = "Failed to generate response!"


def main():
    path = sys.argv[1]
    if not os.path.exists(path):
        print(0)
        return
    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    print(sum(1 for record in records.values() if record.get("response") and record["response"] != FAILED))


if __name__ == "__main__":
    main()
