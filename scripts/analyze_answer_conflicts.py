"""Check whether duplicated / conflicting answers among voted terminals split the vote.

Two phenomena are measured per question:
  1. node_conflict  - a single terminal node carries two answers: the model's own
     (code_check.original_answer) and the Python-computed one (code_check.result) differ.
  2. dup_question   - two or more voted terminals ask the SAME (normalised) sub-question
     but give DIFFERENT answers, i.e. temperature sampling produced near-duplicate siblings
     that split the vote.

    python -I scripts/analyze_answer_conflicts.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

RUNS = {
    "v5.1": ["newoutputs/aime2026_vpw_v5_1"],
    "v5.2": ["newoutputs/aime2026_vpw_v5_2_wrong13", "newoutputs/aime2026_vpw_v5_2_right17"],
}


def last_int(text):
    if text is None:
        return None
    found = re.findall(r"-?\d+", str(text).replace(",", ""))
    return int(found[-1]) if found else None


def norm_question(q):
    if not q:
        return ""
    q = re.sub(r"\[Type [ABC]\]", "", str(q))
    return re.sub(r"\s+", " ", q).strip().lower()


def load_run(dirs):
    trees, rows = {}, {}
    for d in dirs:
        for p in Path(ROOT / d / "trees").glob("*.tree.json"):
            try:
                trees[int(p.name.split(".")[0])] = json.loads(p.read_text(encoding="utf-8"))
            except (ValueError, json.JSONDecodeError):
                pass
        rp = ROOT / d / "results.jsonl"
        if rp.exists():
            for line in rp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows[r["id"]] = r
    return trees, rows


def analyse(tree):
    nodes = {n["id"]: n for n in tree["nodes"]}
    voted = [nodes.get(v["node"], {}) for v in tree["final"].get("vote_terminals", [])]
    answers = [v["answer"] for v in tree["final"].get("vote_terminals", [])]

    node_conflicts = 0
    for n in voted:
        cc = n.get("code_check") or {}
        if cc.get("status") == "code_differs":
            model_ans, code_ans = cc.get("original_answer"), cc.get("result")
            if last_int(model_ans) != last_int(code_ans):
                node_conflicts += 1

    # duplicated near-identical sub-question with different answers
    by_q = {}
    for n, a in zip(voted, answers):
        q = norm_question(n.get("question"))
        if not q:
            continue
        by_q.setdefault(q, []).append(last_int(a))
    dup_question = sum(1 for q, vals in by_q.items() if len(set(vals)) > 1)

    ints = [last_int(a) for a in answers]
    distinct = len(set(x for x in ints if x is not None))
    return {
        "terminals": len(voted),
        "node_conflicts": node_conflicts,
        "dup_question": dup_question,
        "distinct_answers": distinct,
    }


def main():
    for name, dirs in RUNS.items():
        trees, rows = load_run(dirs)
        ids = sorted(set(trees) & set(rows))
        buckets = {"correct": [], "wrong": []}
        for qid in ids:
            stats = analyse(trees[qid])
            buckets["correct" if rows[qid].get("correct") else "wrong"].append((qid, stats, rows[qid]))

        print(f"\n===== {name}  (n={len(ids)}) =====")
        for label, items in buckets.items():
            if not items:
                continue
            n = len(items)
            term = sum(s["terminals"] for _, s, _ in items) / n
            conf = sum(1 for _, s, _ in items if s["node_conflicts"]) / n
            dup = sum(1 for _, s, _ in items if s["dup_question"]) / n
            split = sum(1 for _, s, _ in items if s["distinct_answers"] >= 2) / n
            print(f"{label:<8} n={n:2d}  terminals/q={term:.2f}  "
                  f"node-conflict {conf:.0%}  dup-question {dup:.0%}  >=2 distinct answers {split:.0%}")

        # gold present in terminals but not the winner
        missed = [qid for qid in ids
                  if not rows[qid].get("correct")
                  and any(last_int(a) == int(rows[qid]["gold"]) for a in (rows[qid].get("terminal_answers") or []))]
        print(f"gold-in-terminals-but-lost: {missed}")
        for qid in missed:
            s = analyse(trees[qid])
            print(f"   id={qid:2d} gold={rows[qid]['gold']:>6} "
                  f"terminals={s['terminals']} conflicts={s['node_conflicts']} "
                  f"dupQ={s['dup_question']} distinct={s['distinct_answers']}")


if __name__ == "__main__":
    main()
