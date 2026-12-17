"""Collect every sub-question / sub-answer from the finished type-C trees, with the old judge's scores.

Output: nodes.jsonl (all nodes) and sample.jsonl (stratified sample).
Stratum = old answer judge said 'correct' (r1 >= 0.5) vs 'wrong' (r1 < 0.5).
Identical (problem, depth, sub-question, sub-answer) pairs are kept once.
"""
import json, pickle, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RUN = ROOT / "newoutputs" / "aime2026_typeC_vpw_v5_7_3_qwen30b_r6_fix1"
OUT = Path(__file__).resolve().parent
N_SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SEED = 0

problems = {r["id"]: r for r in (json.loads(l) for l in open(ROOT / "data/AIME2026/aime2026.jsonl", encoding="utf-8") if l.strip())}

nodes = []
def walk(node, node_id, pid):
    if node_id != "0":
        chk = getattr(node, "code_check", None) or {}
        nodes.append({
            "pid": pid, "node": node_id, "depth": node.depth,
            "problem": problems[pid]["problem"], "gold": str(problems[pid]["answer"]),
            "history_q": list(node.sub_questions[:-1]), "history_a": list(node.sub_answers[:-1]),
            "sub_question": node.sub_questions[-1], "sub_answer": node.sub_answers[-1],
            "source": getattr(node, "generation_source", "normal"), "code_status": chk.get("status"),
            "is_terminal": bool(node.is_terminal), "r0": node._r0, "r1": node._r1,
        })
    for i, c in enumerate(list(getattr(node, "children", []) or [])):
        walk(c, f"{node_id}.{i}", pid)
    for i, c in enumerate(list(getattr(node, "reserve_pool", []) or [])):
        walk(c, f"{node_id}.r{i}", pid)

for pid in (3, 5, 10, 12, 14, 18, 21, 23, 25, 27):
    walk(pickle.load(open(RUN / "trees" / f"{pid}.pkl", "rb")), "0", pid)

seen, uniq = set(), []
for n in nodes:
    key = (n["pid"], n["depth"], n["sub_question"], n["sub_answer"])
    if key in seen:
        continue
    seen.add(key); uniq.append(n)
for i, n in enumerate(uniq):
    n["uid"] = i

with open(OUT / "nodes.jsonl", "w", encoding="utf-8") as f:
    for n in uniq:
        f.write(json.dumps(n, ensure_ascii=False) + "\n")

hi = [n for n in uniq if n["r1"] >= 0.5]
lo = [n for n in uniq if n["r1"] < 0.5]
rng = random.Random(SEED)
k_hi = min(len(hi), N_SAMPLE // 2)
k_lo = N_SAMPLE - k_hi
sample = rng.sample(hi, k_hi) + rng.sample(lo, min(len(lo), k_lo))
sample.sort(key=lambda n: (n["pid"], n["uid"]))
with open(OUT / "sample.jsonl", "w", encoding="utf-8") as f:
    for n in sample:
        f.write(json.dumps(n, ensure_ascii=False) + "\n")
print(f"all nodes={len(nodes)}  unique={len(uniq)}  old-judge 'correct'(r1>=0.5)={len(hi)}  'wrong'={len(lo)}")
print(f"sample={len(sample)} (correct-stratum {k_hi}, wrong-stratum {len(sample)-k_hi}); per problem:",
      {p: sum(1 for n in sample if n['pid'] == p) for p in sorted({n['pid'] for n in sample})})
