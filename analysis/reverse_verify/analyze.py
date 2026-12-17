"""Confusion matrices of the old judge and the reverse-verification variants vs. my labels."""
import json, math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
N_AB, N_SOLVE = 5, 3
POOL = {True: 154, False: 397}     # old-judge-"correct" / "wrong" pools among the 551 unique nodes
N_STRATUM = {True: 150, False: 150}


def load(stage):
    p = OUT / f"{stage}.jsonl"
    return {json.loads(l)["key"]: json.loads(l) for l in open(p, encoding="utf-8")} if p.exists() else {}


A, B, CS, CC = load("A"), load("B"), load("C_solve"), load("C_compare")
nodes = [json.loads(l) for l in open(HERE / "sample_labeled.jsonl", encoding="utf-8")]

rows = []
for x in nodes:
    k = f"{x['pid']}:{x['uid']}"
    if k not in A or k not in B or k not in CS:
        continue
    va, vb = A[k]["verdicts"], B[k]["verdicts"]
    a_yes = sum(v == "YES" for v in va) / N_AB
    b_incons = sum(v == "INCONSISTENT" for v in vb) / N_AB
    b_cons = sum(v == "CONSISTENT" for v in vb) / N_AB
    same = sum(1 for j in range(N_SOLVE) if CC.get(f"{k}#{j}", {}).get("verdicts", [None])[0] == "SAME")
    rows.append({
        "key": k, "pid": x["pid"], "label": x["label"], "stratum": x["r1"] >= 0.5, "r1": x["r1"],
        "old": x["r1"] >= 0.5, "A": a_yes >= 0.5, "B": b_incons < 0.5, "B_strict": b_cons >= 0.5,
        "C": same >= 2, "a_yes": a_yes, "b_incons": b_incons, "b_cons": b_cons, "same": same,
    })
for r in rows:
    r["A&B"] = r["A"] and r["B"]
    r["A&Bs"] = r["A"] and r["B_strict"]
    r["A&C"] = r["A"] and r["C"]
    r["A&B&C"] = r["A"] and r["B"] and r["C"]
    r["maj(A,B,C)"] = (r["A"] + r["B"] + r["C"]) >= 2

print(f"nodes scored: {len(rows)} / {len(nodes)}")
print("labels:", dict(Counter(r["label"] for r in rows)))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


METHODS = ["old", "A", "B", "B_strict", "C", "A&B", "A&Bs", "A&C", "A&B&C", "maj(A,B,C)"]


def scenario(name, pos, neg):
    sub = [r for r in rows if r["label"] in pos | neg]
    print(f"\n=== {name}  (truth-correct = {sorted(pos)}, truth-wrong = {sorted(neg)};  n={len(sub)}) ===")
    print(f"{'method':<11}{'TP':>4}{'FN':>4}{'FP':>4}{'TN':>4} | {'FN-rate (correct judged wrong)':<32}{'FP-rate (wrong judged correct)':<32}{'accuracy':>9}"
          f" | weighted FN / FP")
    for m in METHODS:
        tp = sum(1 for r in sub if r["label"] in pos and r[m])
        fn = sum(1 for r in sub if r["label"] in pos and not r[m])
        fp = sum(1 for r in sub if r["label"] in neg and r[m])
        tn = sum(1 for r in sub if r["label"] in neg and not r[m])
        fnr = fn / (tp + fn) if tp + fn else float("nan")
        fpr = fp / (fp + tn) if fp + tn else float("nan")
        lo1, hi1 = wilson(fn, tp + fn)
        lo2, hi2 = wilson(fp, fp + tn)
        acc = (tp + tn) / len(sub)
        # stratum-reweighted to the full 551-node pool
        w = {s: POOL[s] / N_STRATUM[s] for s in POOL}
        wtp = sum(w[r["stratum"]] for r in sub if r["label"] in pos and r[m])
        wfn = sum(w[r["stratum"]] for r in sub if r["label"] in pos and not r[m])
        wfp = sum(w[r["stratum"]] for r in sub if r["label"] in neg and r[m])
        wtn = sum(w[r["stratum"]] for r in sub if r["label"] in neg and not r[m])
        wfnr = wfn / (wtp + wfn) if wtp + wfn else float("nan")
        wfpr = wfp / (wfp + wtn) if wfp + wtn else float("nan")
        print(f"{m:<11}{tp:>4}{fn:>4}{fp:>4}{tn:>4} | {fnr:6.1%} [{lo1:5.1%},{hi1:5.1%}]{'':<10}"
              f"{fpr:6.1%} [{lo2:5.1%},{hi2:5.1%}]{'':<10}{acc:8.1%} | {wfnr:6.1%} / {wfpr:6.1%}")


scenario("S1 main: non-answers count as wrong, premise-wrong nodes excluded", {"C"}, {"W", "N"})
scenario("S2 strict: only substantively-wrong answers as negatives", {"C"}, {"W"})
scenario("S3: premise-wrong (P) counted as wrong", {"C"}, {"W", "N", "P"})

# agreement of the variant verdicts themselves
print("\nraw verdict agreement with old judge (all labeled nodes):")
for m in ["A", "B", "B_strict", "C"]:
    print(f"  {m:<9} accepts {sum(r[m] for r in rows)}/{len(rows)}; agrees with old judge on {sum(r[m] == r['old'] for r in rows)}")
print("\nB verdict mix:", Counter(v for r in B.values() for v in r["verdicts"]))
print("A verdict mix:", Counter(v for r in A.values() for v in r["verdicts"]))
print("C solves with FINAL:", sum(1 for r in CS.values() for f in r["finals"] if f), "/", sum(r["n_requested"] for r in CS.values()))
