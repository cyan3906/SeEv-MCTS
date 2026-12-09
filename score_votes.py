import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).parent


def norm(s):
    s = str(s).strip().lower().replace("$", "").replace(" ", "")
    s = re.sub(r"\.$", "", s)
    s = re.sub(r"^(?:m\+n|p\+q|answer)=", "", s)
    s = re.sub(r"\\[dt]?frac\{(-?\d+)\}\{(-?\d+)\}", r"\1/\2", s)
    return s


def run(ver, orig_pred):
    vf = R / f"vote_outputs/{ver}_votes.json"
    if not vf.exists():
        print(ver, "votes file not ready"); return
    votes = {v["id"]: v for v in json.loads(vf.read_text(encoding="utf-8"))}
    gold = {int(k): v for k, v in json.loads((R / f"vote_inputs/{ver}_gold.json").read_text(encoding="utf-8")).items()}
    n = len(votes); new_ok = old_ok = 0; rows = []
    for pid in sorted(votes):
        w = votes[pid]["winner"]; ok = norm(w) == norm(gold[pid]); oo = orig_pred.get(pid, False)
        new_ok += ok; old_ok += oo
        tie = votes[pid].get("tie")
        rows.append((pid, w, gold[pid], ok, oo, tie))
    print(f"\n=== {ver}: LLM vote {new_ok}/{n} ({new_ok/n*100:.1f}%)  | original vote on same problems {old_ok}/{n} ({old_ok/n*100:.1f}%) ===")
    print("ties:", sum(1 for r in rows if r[5]), " tie-winners correct:", sum(1 for r in rows if r[5] and r[3]))
    for pid, w, g, ok, oo, tie in rows:
        if ok != oo:
            print(f"  id{pid}: winner={w!r} gold={g} -> {'now OK' if ok else 'now WRONG'} (orig {'OK' if oo else 'wrong'}){' [tie]' if tie else ''}")
    print("  non-matching winners:", [(r[0], r[1], r[2]) for r in rows if not r[3]])


r571 = {json.loads(l)["id"]: json.loads(l)["correct"] for l in open(R / "newoutputs/aime2026_vpw_v5_7_1_interactive_r6/results.jsonl", encoding="utf-8")}
g56 = json.load(open(R / "newoutputs/aime2026_vpw_v5_6_qwen30b_r6/generation.json", encoding="utf-8"))
r56 = {e["id"]: str(e.get("response", "")).strip() == str(e["answer"]).strip() for e in g56.values() if "decision" in e}
run("v56", r56)
run("v571", r571)
