"""Run mctsv8_a (original MCTS, no pruning) on AIME2026 with DeepSeek.

    .venv/Scripts/python.exe -u scripts/run_mctsv8_aime2026.py --n 1 --out newoutputs/mctsv8_a/aime2026_smoke
    .venv/Scripts/python.exe -u scripts/run_mctsv8_aime2026.py

Thin wrapper over scripts/run_mctsv8_math500.py: the search, tree recording (docs/mctsv8-tree-recording.md)
and token accounting are the same code. Differences: AIME2026 jsonl loader, an added `correct` field
(integer match), default output newoutputs/mctsv8_a/aime2026. Questions run one at a time by default so the
per-question token deltas are exact.
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from omegaconf import OmegaConf  # noqa: E402

import run_mctsv8_math500 as base  # noqa: E402  (importing it also applies the gateway-prefix patch)
from mllms.deepseek_model import DeepSeek_Model  # noqa: E402
from prompt_methods.mctsv8 import tracing  # noqa: E402


def load_records(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    records = [{"id": r["id"], "problem": r["problem"], "gold": str(r["answer"]), "subject": None, "level": None}
               for r in rows]
    if len({str(r["id"]) for r in records}) != len(records):
        raise ValueError("duplicate question ids")
    return records


def last_int(text):
    """Last integer in the voted answer text ('... = 21 + 49 = 70' -> 70), else None."""
    if text is None:
        return None
    found = re.findall(r"-?\d+", str(text).replace(",", ""))
    return int(found[-1]) if found else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30, help="first N questions")
    p.add_argument("--data", default=str(ROOT / "data" / "AIME2026" / "aime2026.jsonl"))
    p.add_argument("--out", default=str(ROOT / "newoutputs" / "aime2026_vrest"))
    p.add_argument("--rollouts", type=int, default=8)
    p.add_argument("--max-concurrency", type=int, default=16)
    p.add_argument("--max-rps", type=float, default=0)
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--question-workers", type=int, default=1)
    p.add_argument("--use-system-proxy", action="store_true")
    args = p.parse_args()
    if not args.use_system_proxy:
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trees_dir = out / "trees"
    tracing.install(base.v8_module)

    records = load_records(args.data)[: args.n]
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / "deepseek.yaml")
    llm_cfg.max_concurrency = args.max_concurrency
    llm_cfg.max_rps = args.max_rps
    llm_cfg.max_workers = max(llm_cfg.max_workers, args.max_concurrency)
    llm_cfg.timeout = args.timeout
    llm_cfg.retries = args.retries
    pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / f"{base.PROMPT_METHOD}.yaml")
    pm_cfg.mcts_rollouts = args.rollouts
    if pm_cfg.prune_low_reward_nodes:
        raise SystemExit("baseline must run without pruning (prune_low_reward_nodes must be False)")
    cfg = OmegaConf.create({"llm": llm_cfg, "prompt_method": pm_cfg, "reward_method": "self_consistency"})
    model = DeepSeek_Model(cfg.llm, cfg)

    (out / "config.json").write_text(json.dumps({
        "method": base.PROMPT_METHOD, "dataset": "aime2026", "data_file": args.data, "n_questions": len(records),
        "model_id": model.model_id, "llm": OmegaConf.to_container(llm_cfg),
        "prompt_method": OmegaConf.to_container(pm_cfg), "question_workers": args.question_workers,
        "runner_patches": ["extract_sub_questions_and_answers: cut after last prefix occurrence (gateway repeats prefix)",
                           "urllib direct connection (system proxy bypassed)" if not args.use_system_proxy else "system proxy",
                           "tree recording: prompt_methods/mctsv8/tracing.py"],
        "grading": "correct = last integer in voted answer == gold integer",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    results_path = out / "results.jsonl"
    done = base.load_done(results_path)
    todo = [r for r in records if str(r["id"]) not in done]
    print(f"{base.PROMPT_METHOD} on aime2026: {len(records)} questions, {len(done)} done, {len(todo)} to run")
    print(f"model={model.model_id} rollouts={pm_cfg.mcts_rollouts} depth={pm_cfg.decompose_question_num} "
          f"tree_width={pm_cfg.tree_width} return_num={pm_cfg.return_num} prune={pm_cfg.prune_low_reward_nodes} "
          f"question_workers={args.question_workers}", flush=True)

    t0 = time.time()
    rows = list(done.values())

    def run_one(record):
        before = model.usage_snapshot()
        row = base.solve(record, model, cfg, trees_dir)
        after = model.usage_snapshot()
        gen = {k: after["by_kind"]["generation"][k] - before["by_kind"]["generation"][k] for k in after["by_kind"]["generation"]}
        rew = {k: after["by_kind"]["reward"][k] - before["by_kind"]["reward"][k] for k in after["by_kind"]["reward"]}
        # Output tokens = generation only. Reward (Yes/No judge) tokens are kept apart and never added in.
        row["completion_tokens"] = gen["completion_tokens"]
        row["generation_prompt_tokens"] = gen["prompt_tokens"]
        row["reward_prompt_tokens"] = rew["prompt_tokens"]
        row["reward_completion_tokens"] = rew["completion_tokens"]
        row["generation_requests"], row["reward_requests"] = gen["requests"], rew["requests"]
        row["correct"] = (not row.get("error")) and last_int(row.get("pred")) == int(record["gold"])
        with open(results_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = "ERR" if row.get("error") else ("OK " if row["correct"] else "BAD")
        print(f"[{mark}] id={row['id']} pred={row.get('pred')!r} gold={row['gold']!r} req={row['requests']} "
              f"fail={row['failed_requests']} in_tok={row['prompt_tokens']} out_tok={row['completion_tokens']} "
              f"{row['seconds']}s", flush=True)
        return row

    with ThreadPoolExecutor(max(1, args.question_workers)) as pool:
        rows += list(pool.map(run_one, todo))

    rows.sort(key=lambda r: str(r["id"]))
    errors = [r for r in rows if r.get("error")]
    correct = sum(bool(r.get("correct")) for r in rows)
    summary = {
        "method": base.PROMPT_METHOD, "dataset": "aime2026", "questions": len(rows), "errors": len(errors),
        "correct": correct, "accuracy": correct / len(rows) if rows else None,
        "wall_seconds_this_run": round(time.time() - t0, 1),
        # sums over per-question deltas (exact with --question-workers 1; also covers resumed questions)
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in rows),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in rows),  # generation only
        "reward_prompt_tokens": sum(r.get("reward_prompt_tokens", 0) for r in rows),
        "reward_completion_tokens": sum(r.get("reward_completion_tokens", 0) for r in rows),  # NOT in completion_tokens
        "requests": sum(r.get("requests", 0) for r in rows),
        "failed_requests": sum(r.get("failed_requests", 0) for r in rows),
        # process-wide counters of THIS run, split by call kind
        "process_stats": {**{k: model.stats[k] for k in ("requests", "failed", "retries", "prompt_tokens",
                                                          "unparsed_rewards")},
                          "completion_tokens_generation_only": model.stats["by_kind"]["generation"]["completion_tokens"]},
        "process_by_kind": model.stats["by_kind"],
        "rate_limiter": model.limiter.snapshot(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
