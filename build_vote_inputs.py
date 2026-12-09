"""Build gold-free voting inputs for v5.7.1 and v5.6.

value of a terminal candidate = mean `reward` of its non-root, non-terminal ancestors
(terminal nodes themselves are never scored, so their own reward is always 0/None).
"""
import json
import pickle
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).parent
OUT = ROOT / "vote_inputs"
OUT.mkdir(exist_ok=True)

EXPLICIT = re.compile(r"\banswer\s+is\b\s*[:：\-]?\s*(\S.*)", re.I | re.S)


def has_explicit(text):
    m = EXPLICIT.search(text or "")
    return bool(m and m.group(1).strip(" \t\r\n.,;:：$"))


def collect_terminals(root):
    """[(node, path_value)]; `parent` pointers are lost in the pickles, so carry the path down from the root."""
    out, stack = [], [(root, [])]
    while stack:
        n, path = stack.pop()
        if getattr(n, "is_terminal", False) and n.sub_answers:
            vals = [v for v in path + [getattr(n, "reward", None)] if v is not None]
            out.append((n, round(sum(vals) / len(vals), 4) if vals else 0.0))
        nxt = path if n is root else path + [getattr(n, "reward", None)]
        for c in getattr(n, "children", []):
            stack.append((c, nxt))
    return out


def build(version, problems, tree_dir, mcts_name):
    inputs, gold = [], {}
    for p in problems:
        pid = p["id"]
        gold[pid] = str(p["gold"])
        mp = tree_dir / mcts_name.format(pid=pid)
        terminals = collect_terminals(pickle.load(open(mp, "rb")).root)
        pool = {}
        for n, v in terminals:
            pool.setdefault(n.sub_answers[-1].strip(), []).append(v)
        cands, dropped = [], 0
        for i, text in enumerate(p["terminal_answers"], 1):
            vs = pool.get(text.strip()) or []
            value = vs.pop(0) if vs else None
            if not has_explicit(text):
                dropped += 1
                continue
            cands.append({"index": i, "value": value, "text": text})
        inputs.append({"id": pid, "question": p["question"], "candidates": cands, "dropped_no_explicit": dropped})
    (OUT / f"{version}_input.json").write_text(json.dumps(inputs, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / f"{version}_gold.json").write_text(json.dumps(gold, ensure_ascii=False), encoding="utf-8")
    missing = sum(1 for x in inputs for c in x["candidates"] if c["value"] is None)
    print(version, "problems", len(inputs), "candidates", sum(len(x["candidates"]) for x in inputs),
          "unmatched-value", missing)


# v5.7.1
rows = [json.loads(l) for l in open(ROOT / "newoutputs/aime2026_vpw_v5_7_1_interactive_r6/results.jsonl", encoding="utf-8")]
build("v571", rows, ROOT / "newoutputs/aime2026_vpw_v5_7_1_interactive_r6/trees", "{pid}mcts.pkl")

# v5.6 (Hydra format)
g = json.load(open(ROOT / "newoutputs/aime2026_vpw_v5_6_qwen30b_r6/generation.json", encoding="utf-8"))
rows56 = []
for k, e in g.items():
    if "decision" not in e:
        print("v56 skip problem", e["id"], "(no decision)")
        continue
    rows56.append({"id": e["id"], "gold": e["answer"], "question": e["problem"],
                   "terminal_answers": e["decision"]["memory"]["max_vote_terminal"]["sub_answers"]})
build("v56", rows56, ROOT / "newoutputs/aime2026_vpw_v5_6_qwen30b_r6/tree_results", "{pid}mcts.pkl")
