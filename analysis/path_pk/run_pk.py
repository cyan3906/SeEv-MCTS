"""Pairwise path PK on Q3: the one path that reached the gold answer vs. paths that reached a wrong answer.

The judge (qwen30b) sees the problem and two reasoning paths in random label order and must pick the
one more likely to be correct. It is never told which path holds the gold answer. Each pair is judged
in both label orders, n samples each, to separate a real preference from position bias.

Usage: python analysis/path_pk/run_pk.py [--n 5]
"""
import argparse
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf  # noqa: E402
from mllms.qwen30b_model import Qwen30B_Model  # noqa: E402

OUT = ROOT / "newoutputs"
OLD = OUT / "aime2026_typeC_vpw_v5_7_3_qwen30b_r6_fix1" / "trees" / "3.tree.json"
NEW = OUT / "aime2026_typeC_vpw_v5_7_3_qwen30b_r6_gate1" / "trees" / "3.tree.json"

PK_PROMPT = """You are grading two candidate reasoning paths for the same competition problem. Exactly one final answer can be right.

Problem:
{question}

=== Path A ===
{path_a}

=== Path B ===
{path_b}

Check the key steps yourself (what the region of valid points is, and what the ratio of areas is). Decide which path's final result is more likely correct.
Reply with at most 8 lines of reasoning, then a last line exactly in the form "WINNER: A" or "WINNER: B"."""


def path_text(tree, node_id):
    by = {n["id"]: n for n in tree["nodes"]}
    chain = []
    while node_id:
        node = by[node_id]
        if node["question"]:
            chain.append(node)
        node_id = node["parent"]
    steps = []
    for i, node in enumerate(reversed(chain), 1):
        answer = re.sub(r"\s*\[Type [ABC]\]\s*$", "", node["answer"].strip())
        steps.append(f"Step {i}. {node['question'].strip()}\n  Result: {answer}")
    return "\n".join(steps)


def ask(model, prompt, n):
    reply = model.get_response(messages=[{"role": "user", "content": prompt}], n=n, temperature=0.7,
                               continue_final_message=False, max_tokens=1500)
    return reply.get("response", []) if isinstance(reply, dict) else []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    sys.stdout.reconfigure(encoding="utf-8")

    old, new = (json.load(open(p, encoding="utf-8")) for p in (OLD, NEW))
    question = next(json.loads(l)["question"] for l in open(OUT / "aime2026_typeC_vpw_v5_7_3_qwen30b_r6_fix1" / "results.jsonl",
                                                          encoding="utf-8") if json.loads(l)["id"] == 3)
    gold_path = path_text(old, "0.2")                                   # ends in 29+50 = 79
    opponents = {
        "wrong_19559 (old run, top vote)": path_text(old, "0.5.1.1"),
        "wrong_16241 (new run, top vote)": path_text(new, "0.0.1.0.0.0.0.0"),
    }
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / "qwen30b.yaml")
    pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / "mctsv8_vpw_v5_7_3.yaml")
    cfg = OmegaConf.create({"llm": llm_cfg, "prompt_method": pm_cfg, "reward_method": "self_consistency"})
    model = Qwen30B_Model(cfg.llm, cfg)

    results = {}
    for name, wrong_path in opponents.items():
        for order in ("gold_first", "gold_second"):
            a, b = (gold_path, wrong_path) if order == "gold_first" else (wrong_path, gold_path)
            replies = ask(model, PK_PROMPT.format(question=question, path_a=a, path_b=b), args.n)
            picks = [(re.findall(r"WINNER:\s*([AB])", r) or [None])[-1] for r in replies]
            gold_label = "A" if order == "gold_first" else "B"
            wins = sum(1 for p in picks if p == gold_label)
            valid = sum(1 for p in picks if p)
            results[f"{name} | {order}"] = {"gold_label": gold_label, "picks": picks, "gold_wins": wins, "valid": valid,
                                            "sample_reply": replies[0] if replies else None}
            print(f"{name} | {order}: gold path wins {wins}/{valid}  picks={picks}", flush=True)
    (ROOT / "analysis" / "path_pk" / "out" / "q3_pk.json").write_text(
        json.dumps({"gold_path": gold_path, "opponents": opponents, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8")
