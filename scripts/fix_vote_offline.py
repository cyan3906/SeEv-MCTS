"""Offline vote fixing: re-vote using integer-based voting instead of text-based.

Reads existing tree.json files and results.jsonl, re-votes by extracting integers
from terminal answers, and writes results_fixed.jsonl with corrected predictions.

Usage:
    python scripts/fix_vote_offline.py --run newoutputs/aime2026_vpw_v5_2_r6
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def last_int(text):
    if text is None:
        return None
    found = re.findall(r"-?\d+", str(text).replace(",", ""))
    return int(found[-1]) if found else None


def vote_by_integer(terminal_answers):
    """Vote by extracting integers from each answer, counting integer occurrences."""
    ints = [last_int(a) for a in terminal_answers]
    counts = Counter(x for x in ints if x is not None)
    if not counts:
        return None, {}
    winner_int, winner_count = counts.most_common(1)[0]
    # Find one original answer text that extracts to winner_int
    winner_text = None
    for ans in terminal_answers:
        if last_int(ans) == winner_int:
            winner_text = ans
            break
    return winner_int, {"winner": winner_int, "count": winner_count, "distribution": dict(counts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output dir containing results.jsonl and trees/")
    args = ap.parse_args()

    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir

    results_in = run_dir / "results.jsonl"
    results_out = run_dir / "results_fixed.jsonl"
    trees_dir = run_dir / "trees"

    if not results_in.exists():
        print(f"Error: {results_in} not found")
        return

    rows = [json.loads(line) for line in results_in.read_text(encoding="utf-8").splitlines() if line.strip()]
    trees = {}
    if trees_dir.exists():
        for path in trees_dir.glob("*.tree.json"):
            try:
                trees[int(path.name.split(".")[0])] = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, json.JSONDecodeError):
                continue

    fixed_rows = []
    changes = []
    for row in rows:
        qid = row["id"]
        gold = int(row["gold"])
        old_pred = row.get("pred")
        old_correct = row.get("correct")

        # Re-vote using integer-based voting
        terminal_answers = row.get("terminal_answers", [])
        new_pred_int, vote_info = vote_by_integer(terminal_answers)
        new_correct = new_pred_int == gold if new_pred_int is not None else False

        # Find the actual answer text for the winner
        new_pred_text = str(new_pred_int) if new_pred_int is not None else old_pred

        # Update row
        row_fixed = row.copy()
        row_fixed["pred"] = new_pred_text
        row_fixed["pred_int"] = new_pred_int
        row_fixed["correct"] = new_correct
        row_fixed["vote_method"] = "integer"
        row_fixed["vote_distribution"] = vote_info.get("distribution", {})

        fixed_rows.append(row_fixed)

        # Track changes
        if old_correct != new_correct or last_int(old_pred) != new_pred_int:
            changes.append({
                "id": qid,
                "gold": gold,
                "old_pred": last_int(old_pred),
                "new_pred": new_pred_int,
                "old_correct": old_correct,
                "new_correct": new_correct,
            })

    # Write fixed results
    with open(results_out, "w", encoding="utf-8") as f:
        for row in fixed_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Summary
    old_correct = sum(1 for r in rows if r.get("correct"))
    new_correct = sum(1 for r in fixed_rows if r.get("correct"))
    print(f"Results written to: {results_out}")
    print()
    print(f"Original accuracy: {old_correct}/{len(rows)} ({100*old_correct/len(rows):.1f}%)")
    print(f"Fixed accuracy:    {new_correct}/{len(rows)} ({100*new_correct/len(rows):.1f}%)")
    print(f"Net change:        {new_correct - old_correct:+d} questions")
    print()

    if changes:
        print(f"Changed predictions ({len(changes)} questions):")
        for c in changes:
            status = "FIX" if c["new_correct"] and not c["old_correct"] else \
                     "BREAK" if c["old_correct"] and not c["new_correct"] else "DIFF"
            print(f"  [{status}] id={c['id']:2d} gold={c['gold']:>4} | "
                  f"old={c['old_pred']:>4} -> new={c['new_pred']:>4}")


if __name__ == "__main__":
    main()
