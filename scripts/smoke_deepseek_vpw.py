"""Smoke test: run ONE GSM8K question through the real VPW pipeline with DeepSeek as
generator and reward model. Imports only the VPW modules (no vllm / torch needed).

    .venv/Scripts/python.exe scripts/smoke_deepseek_vpw.py [--id 1] [--rollouts 2] [--depth 4] [--return-num 3]

Small defaults on purpose: one expansion costs roughly 8 generations + 16 * return_num rewards.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from mllms.deepseek_model import DeepSeek_Model  # noqa: E402
from prompt_methods.mctsv8_vpw.chartqa_mcts import mcts_forward_vpw  # noqa: E402


def to_float(text):
    try:
        return float(str(text).replace(",", "").replace("$", "").strip().rstrip("."))
    except ValueError:
        import re

        found = re.findall(r"-?\d[\d,]*\.?\d*", str(text))
        return float(found[-1].replace(",", "")) if found else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", default="1")
    parser.add_argument("--rollouts", type=int, default=2)
    parser.add_argument("--depth", type=int, default=4, help="decompose_question_num")
    parser.add_argument("--return-num", type=int, default=3, help="reward samples per judgement")
    args = parser.parse_args()

    records = json.load(open(ROOT / "data" / "test_seed42_n300.json", encoding="utf-8"))
    record = next(r for r in records if str(r["id"]) == str(args.id))

    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / "deepseek.yaml")
    pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / "mctsv8_vpw.yaml")
    pm_cfg.mcts_rollouts = args.rollouts
    pm_cfg.decompose_question_num = args.depth
    pm_cfg.return_num = args.return_num
    cfg = OmegaConf.create({"llm": llm_cfg, "prompt_method": pm_cfg, "reward_method": "self_consistency"})

    model = DeepSeek_Model(cfg.llm, cfg)
    print(f"model={model.model_id} rollouts={args.rollouts} depth={args.depth} return_num={args.return_num}")
    print("question:", record["problem"], "\ngold:", record["solution"], "\n")

    start = time.time()
    result = mcts_forward_vpw(record["problem"], None, False, None, model, cfg, embedding_model=None)
    elapsed = time.time() - start

    memory = result["memory"]["max_vote_terminal"]
    audit = result["memory"]["vpw_tree_audit"]
    print("terminal answers:", memory["sub_answers"])
    print("extract status:", result["answer_extract_status"], "| valid votes:", memory["valid_vote_count"],
          "| excluded:", memory["excluded_vote_count"])
    print("final response:", repr(result["response"]))
    pred, gold = to_float(result["response"]), to_float(record["solution"])
    print("pred:", pred, "gold:", gold, "correct:", pred is not None and gold is not None and abs(pred - gold) < 1e-6)

    stages = {}
    for node in audit:
        stages[node["search_stage"]] = stages.get(node["search_stage"], 0) + 1
    print(f"tree nodes: {len(audit)}  by stage: {stages}  "
          f"reserve opened: {sum(n['reserve_opened_count'] for n in audit)}")
    print(f"time: {elapsed:.0f}s  stats: {model.stats}")


if __name__ == "__main__":
    main()
