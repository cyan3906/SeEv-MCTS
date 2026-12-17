"""Re-vote AIME2026 v5.2 r10 terminals with the rules of prompt_methods/mctsv8_vpw_v5_7_3/llm_vote_prompt.md.

Rule-based emulation of the prompt (no LLM call): extract the "The answer is X" clause, normalize, group,
majority wins, ties broken by mean node value (null -> 0.0), then smaller earliest index.
Input : <run_dir>/trees/<id>.tree.json  (final.vote_terminals = node, value, answer) + results.jsonl (gold)
Output: <out_dir>/vote_rescore.json
Usage : python -I vote_rescore.py <run_dir> <out_dir>
"""
import json
import re
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

CLAUSE = re.compile(r"(?:final answer|answer) is\s*(.*)$", re.S | re.I)
NUM = re.compile(r"^-?\d+(?:\.\d+)?(?:/-?\d+)?$")


def clause(text):
    """Text after the LAST 'answer is' (explicit-answer terminals only); None if there is none / it is empty."""
    parts = re.split(r"(?:final answer|answer) is", text or "", flags=re.I)
    if len(parts) < 2:
        return None
    tail = re.sub(r"\[Type [ABC]\]", "", parts[-1]).strip()
    tail = tail.rstrip(".").strip()
    return tail or None


def normalize(tail):
    """-> (normalized answer or None if INVALID)."""
    if tail is None:
        return None
    s = tail.replace("$", "").replace("\\(", "").replace("\\)", "").replace("\\,", "").replace("\\!", "")
    s = re.sub(r"\\[dt]?frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(-?\d+)\s*\}", r"\1/\2", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = s.strip().rstrip(".").strip()
    if ";" in s:                                    # "d=15/2; m+n=17" -> the last assignment
        s = s.split(";")[-1].strip()
    s = re.sub(r"^[A-Za-z_\\{}\s\+\-\*\(\)\d]*?=\s*", "", s) if "=" in s else s   # drop "name=" prefix
    s = s.replace(" ", "")
    if not NUM.match(s):
        return None                                  # description / expression -> INVALID
    if "/" in s:
        a, b = s.split("/")
        if int(b) == 0:
            return None
        f = Fraction(int(a), int(b))
        return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
    if "." in s:
        f = Fraction(s)
        return str(f.numerator) if f.denominator == 1 else s
    return str(int(s))


def vote(cands):
    """cands: [(value or None, text)] -> dict like the prompt's JSON output."""
    groups, invalid = defaultdict(list), []
    for idx, (value, text) in enumerate(cands):
        norm = normalize(clause(text))
        if norm is None:
            invalid.append(idx)
        else:
            groups[norm].append(idx)
    if not groups:
        return {"groups": [], "invalid": invalid, "tie": False, "winner": "NONE"}
    out = []
    for ans, members in groups.items():
        vals = [(cands[i][0] or 0.0) for i in members]
        out.append({"answer": ans, "votes": len(members), "mean_value": sum(vals) / len(vals), "members": members})
    top = max(g["votes"] for g in out)
    tied = [g for g in out if g["votes"] == top]
    tied.sort(key=lambda g: (-g["mean_value"], g["members"][0]))
    return {"groups": sorted(out, key=lambda g: -g["votes"]), "invalid": invalid, "tie": len(tied) > 1,
            "winner": tied[0]["answer"]}


def gold_norm(g):
    return str(int(re.findall(r"-?\d+", str(g))[-1]))


def main(run_dir, out_dir):
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    rows = [json.loads(line) for line in open(run_dir / "results.jsonl", encoding="utf-8")]
    gold = {int(r["id"]): gold_norm(r["gold"]) for r in rows}
    by_id = defaultdict(list)
    for r in rows:
        by_id[int(r["id"])].append(r)

    result = {}
    for i in range(1, 31):
        tree = json.load(open(run_dir / "trees" / f"{i}.tree.json", encoding="utf-8"))
        vt = tree["final"]["vote_terminals"]
        cands = [(v.get("value"), v["answer"]) for v in vt]
        v = vote(cands)
        norms = [normalize(clause(t)) for _, t in cands]
        # gold present among the terminals of the final tree / among terminals of all recorded runs
        all_norms = set()
        for r in by_id[i]:
            all_norms |= {normalize(clause(t)) for t in (r.get("terminal_answers") or [])}
        result[i] = {
            "gold": gold[i],
            "winner": v["winner"],
            "correct": v["winner"] == gold[i],
            "tie": v["tie"],
            "invalid": v["invalid"],
            "groups": v["groups"],
            "n_candidates": len(cands),
            "gold_in_tree_terminals": gold[i] in norms,
            "gold_in_any_run_terminals": gold[i] in all_norms,
            "old_pred_last_row": by_id[i][-1]["pred"],
            "old_correct_last_row": by_id[i][-1]["correct"],
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vote_rescore.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
