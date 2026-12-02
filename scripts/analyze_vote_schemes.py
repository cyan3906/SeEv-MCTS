"""Offline comparison of terminal-answer voting schemes over saved MCTS trees.

Uses trees/<id>.tree.json produced by run_vpw_v5_aime2026.py, so no model calls.

    python -I scripts/analyze_vote_schemes.py --run newoutputs/math500_level5_vpw_v5_1 --dataset math500_level5
    python -I scripts/analyze_vote_schemes.py --run newoutputs/aime2026_vpw_v5_1 --dataset aime2026
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from prompt_methods.mctsv8.utils_call import extract_explicit_answer  # noqa: E402
import math500_grade  # noqa: E402

VALID_CC = ("verified", "code_answer")


def last_int(text):
    if text is None:
        return None
    found = re.findall(r"-?\d+", str(text).replace(",", ""))
    return int(found[-1]) if found else None


def load_gold(dataset):
    if dataset == "math500_level5":
        rows = json.loads((ROOT / "data" / "math500_level5.json").read_text(encoding="utf-8"))
        return {r["id"]: str((r.get("extra_info") or {})["answer"]) for r in rows}
    rows = [json.loads(l) for l in (ROOT / "data" / "AIME2026" / "aime2026.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["id"]: str(r["answer"]) for r in rows}


def grade_answer(dataset, pred, gold):
    if pred is None:
        return False
    if dataset == "math500_level5":
        return bool(math500_grade.grade(pred, gold)["union_correct"])
    return last_int(pred) is not None and last_int(pred) == last_int(gold)


def tree_votes(tree):
    nodes = {n["id"]: n for n in tree["nodes"]}
    out = []
    for v in tree["final"].get("vote_terminals", []):
        node = nodes.get(v["node"], {})
        cand = extract_explicit_answer(v["answer"])
        out.append({
            "value": v["value"],
            "answer": v["answer"],
            "extracted": cand["extracted_answer"],
            "status": cand["answer_extract_status"],
            "cc": (node.get("code_check") or {}).get("status"),
            "N": node.get("N", 0),
        })
    return out


def filter_votes(votes, scheme):
    votes = [v for v in votes if v["status"] == "ok"]
    if scheme == "count":
        return votes
    if scheme == "exclude_code_differs":
        return [v for v in votes if v["cc"] != "code_differs"]
    if scheme == "verified_only":
        return [v for v in votes if v["cc"] in VALID_CC]
    if scheme == "prefer_verified":
        preferred = [v for v in votes if v["cc"] in VALID_CC]
        return preferred or votes
    if scheme == "exclude_unvisited":
        return [v for v in votes if v["N"] > 0]
    if scheme == "prefer_visited":
        visited = [v for v in votes if v["N"] > 0]
        return visited or votes
    raise ValueError(scheme)


def pick(votes, weight):
    groups = defaultdict(list)
    for v in votes:
        groups[v["extracted"].casefold()].append(v)
    if weight == "count":
        key = max(groups, key=lambda k: len(groups[k]))
    elif weight == "sum":
        key = max(groups, key=lambda k: sum(x["value"] for x in groups[k]))
    return groups[key][0]["extracted"]


SCHEMES = [
    ("count", "count"),
    ("exclude_code_differs", "count"),
    ("verified_only", "count"),
    ("prefer_verified", "count"),
    ("exclude_unvisited", "count"),
    ("prefer_visited", "count"),
    ("count + score-sum", "sum"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output dir containing trees/")
    ap.add_argument("--dataset", choices=("math500_level5", "aime2026"), default="math500_level5")
    args = ap.parse_args()

    run = Path(args.run)
    if not run.is_absolute():
        run = ROOT / run
    gold = load_gold(args.dataset)
    trees = {}
    for path in sorted((run / "trees").glob("*.tree.json")):
        try:
            trees[int(path.name.split(".")[0])] = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, json.JSONDecodeError):
            continue
    ids = sorted(set(trees) & set(gold))

    baseline = None
    for label, weight in SCHEMES:
        scheme = label.split(" + ")[0]
        ok = 0
        for qid in ids:
            votes = filter_votes(tree_votes(trees[qid]), scheme)
            if not votes:
                continue
            if grade_answer(args.dataset, pick(votes, weight), gold[qid]):
                ok += 1
        if baseline is None:
            baseline = ok
        delta = "" if ok == baseline else f"  ({ok - baseline:+d})"
        print(f"{label:<22} {ok:3d}/{len(ids)}  {ok / len(ids):.3f}{delta}")


if __name__ == "__main__":
    main()
