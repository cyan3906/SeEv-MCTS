import json, pickle, math, re
from pathlib import Path
from prompt_methods.mctsv8.utils_call import extract_explicit_answer

ROOTS = [
    Path("newoutput/mctsv8_vpw_rollout8"),
    Path("newoutput/mctsv8_vpw"),
]
BEST_WEIGHT = 0.7
SUPPORT_WEIGHT = 0.3

def extract(text):
    try:
        item = extract_explicit_answer(text or "")
        return item.get("extracted_answer") if item.get("answer_extract_status") == "ok" else None
    except Exception:
        return None

def norm(item, value):
    if value is None:
        return None
    value = str(value).strip()
    question_type = item.get("question_type")
    answer_type = item.get("answer_type")
    choices = item.get("choices") or []
    if question_type == "multi_choice":
        match = re.search(r"\(([A-Za-z])\)", value)
        letter = (match.group(1).upper() if match else value.upper())
        seq = [chr(65 + i) for i in range(len(choices))]
        return ("choice", str(choices[seq.index(letter)]).strip().casefold() if letter in seq else letter.casefold())
    if answer_type == "integer":
        try: return ("num", int(float(value.replace(",", ""))))
        except Exception: pass
    if answer_type == "float":
        try:
            number = re.findall(r"[-+]?\d+(?:\.\d+)?", value.replace(",", ""))[-1]
            return ("num", round(float(number), int(item.get("precision") or 2)))
        except Exception: pass
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", value.replace(",", ""))
    gold = str(item.get("answer", "")).strip()
    if numbers and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", gold):
        return ("num", float(numbers[-1]))
    try: return ("num", round(float(value.replace(",", "").replace("$", "")), 10))
    except Exception: return ("text", value.casefold())

def correct(kind, item, answer):
    if kind == "gsm":
        try: return round(float(str(item.get("solution")).replace(",", "")), 8) == round(float(str(answer).replace(",", "").replace("$", "")), 8)
        except Exception: return False
    return norm(item, answer) == norm(item, str(item.get("answer", "")))

def terminals(mcts):
    out, seen, stack = [], set(), [(mcts.root, 0.0, 0, None)]
    while stack:
        node, total, count, branch = stack.pop()
        if node is None or id(node) in seen: continue
        seen.add(id(node)); new_total = total + float(getattr(node, "reward", 0) or 0); new_count = count + 1
        new_branch = id(node) if count == 1 else branch
        if getattr(node, "is_terminal", False):
            answer = extract((getattr(node, "sub_answers", []) or [""])[-1])
            if answer is not None: out.append({"answer": answer, "score": new_total / new_count})
        else:
            for child in mcts.children.get(node, []): stack.append((child, new_total, new_count, new_branch))
    return out

def evaluate(dataset, kind):
    gen = json.loads((dataset / "generation.json").read_text())
    accuracy = json.loads((dataset / "accuracy.json").read_text()) if (dataset / "accuracy.json").exists() else None
    old_ids = set(map(str, accuracy.get("correct_ids", []))) if accuracy else set()
    rows = []
    for qid, item in gen.items():
        path = dataset / "tree_results" / f"{qid}mcts.pkl"
        if not path.exists(): continue
        with path.open("rb") as handle: mcts = pickle.load(handle)
        ts = terminals(mcts)
        if not ts: continue
        low, high = min(x["score"] for x in ts), max(x["score"] for x in ts); span = high - low or 1.0
        groups = {}
        for term in ts:
            term["norm_score"] = (term["score"] - low) / span
            groups.setdefault(repr(norm(item, term["answer"])), []).append(term)
        answers = []
        for terms in groups.values():
            answers.append({"best": max(x["norm_score"] for x in terms), "support": math.log1p(len(terms)) / math.log1p(len(ts)), "correct": correct(kind, item, terms[0]["answer"])})
        answers.sort(key=lambda x: x["best"], reverse=True)
        global_answer = max(answers, key=lambda x: BEST_WEIGHT * x["best"] + SUPPORT_WEIGHT * x["support"])
        old = str(qid) in old_ids if accuracy else correct(kind, item, extract(item.get("response")) or item.get("response"))
        gap = answers[0]["best"] - (answers[1]["best"] if len(answers) > 1 else 0.0)
        rows.append((old, global_answer["correct"], gap))
    print(dataset, "n=", len(rows), "old=", sum(x[0] for x in rows))
    for threshold in (0.10, 0.15, 0.20):
        new = [candidate if gap >= threshold else old for old, candidate, gap in rows]
        fixed = sum((not old) and value for (old, _, _), value in zip(rows, new))
        regressed = sum(old and (not value) for (old, _, _), value in zip(rows, new))
        print(" threshold", threshold, "new=", sum(new), "fixed=", fixed, "regressed=", regressed, "net=", fixed - regressed)
        if threshold == 0.20 and ("GSM8K" in str(dataset) or "mathvision" in str(dataset).casefold()):
            changed = []
            for index, ((old, candidate, gap), value) in enumerate(zip(rows, new)):
                if old != value:
                    changed.append((old, candidate, round(gap, 4), index))
            print(" changed_detail", changed[:80])
            old_correct_gaps = [gap for old, candidate, gap in rows if old]
            print(" old_correct_gap_summary", {"mean": sum(old_correct_gaps) / len(old_correct_gaps), "median": sorted(old_correct_gaps)[len(old_correct_gaps)//2], "lt_02": sum(g < 0.2 for g in old_correct_gaps), "n": len(old_correct_gaps)})

for root in ROOTS:
    for dataset in sorted(p for p in root.iterdir() if p.is_dir() and (p / "generation.json").exists()):
        name = str(dataset).casefold()
        if "charxiv" in name: continue
        if "gsm8k" in name: kind = "gsm"
        else: kind = "vision"
        evaluate(dataset, kind)
