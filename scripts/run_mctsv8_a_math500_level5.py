"""Run mctsv8_a baseline on MATH500 Level 5 with multi-model support.

Usage:
    python scripts/run_mctsv8_a_math500_level5.py --model qwen30b --rollouts 6 --workers 8
    python scripts/run_mctsv8_a_math500_level5.py --model deepseek --rollouts 6 --workers 4
"""
import argparse
import contextlib
import json
import re
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from mllms.deepseek_model import DeepSeek_Model  # noqa: E402
from mllms.qwen30b_model import Qwen30B_Model  # noqa: E402
from prompt_methods.mctsv8 import chartqa_mcts as v8_module  # noqa: E402
from prompt_methods.mctsv8 import tracing  # noqa: E402
from prompt_methods.mctsv8.chartqa_mcts import mcts_forward_v8  # noqa: E402
from prompt_methods.mctsv8.utils_call import subquestion_prefix  # noqa: E402

PROMPT_METHOD = "mctsv8_a"


def extract_sub_questions_and_answers_last_prefix(response, step):
    """Cut after the LAST occurrence of 'Sub-question <step>:' to handle prefix repetition."""
    prefix = subquestion_prefix.format(step=step, subquestion="").strip()
    parts = response.strip().rsplit(prefix, 1)
    if len(parts) < 2:
        return "", ""
    tail = parts[1]
    sub_question = tail.split("\n")[0].strip()
    sub_answer = re.sub(r"Answer \d+:", "", tail.split("\n")[-1].strip()).strip()
    return sub_question, sub_answer


v8_module.extract_sub_questions_and_answers = extract_sub_questions_and_answers_last_prefix


def load_records(path):
    """Load MATH500 dataset."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    records = []
    for item in raw:
        extra = item.get("extra_info", {})
        records.append({
            "id": item["id"],
            "problem": item["problem"],
            "gold": str(extra["answer"]),
            "subject": extra.get("subject"),
            "level": extra.get("level")
        })
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate question ids")
    return records


def load_done(path):
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    done[str(row["id"])] = row
    return done


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(value))


def solve(record, model, cfg, trees_dir=None):
    """Run mctsv8_a on one question."""
    before = dict(model.stats)
    start = time.time()
    row = {
        "id": record["id"],
        "subject": record["subject"],
        "level": record["level"],
        "question": record["problem"],
        "gold": record["gold"]
    }
    session = None
    if trees_dir is not None:
        pm = cfg.prompt_method
        session = tracing.TraceSession(
            Path(trees_dir) / safe_name(record["id"]),
            {
                "id": record["id"],
                "question": record["problem"],
                "gold": record["gold"],
                "subject": record["subject"],
                "level": record["level"],
                "method": PROMPT_METHOD,
                "model_id": model.model_id,
                "rollouts": pm.mcts_rollouts,
                "tree_width": pm.tree_width,
                "return_num": pm.return_num,
                "decompose_question_num": pm.decompose_question_num,
                "prune_low_reward_nodes": pm.prune_low_reward_nodes
            },
            usage_fn=model.usage_snapshot
        )
    result, error_text = None, None
    try:
        with (session.active() if session is not None else contextlib.nullcontext()):
            result = mcts_forward_v8(record["problem"], None, False, None, model, cfg, embedding_model=None)
        voted = result["memory"]["max_vote_terminal"]
        row.update(
            pred=result["response"],
            raw_response=result.get("raw_response"),
            answer_extract_status=result["answer_extract_status"],
            valid_votes=voted["valid_vote_count"],
            excluded_votes=voted["excluded_vote_count"],
            terminal_answers=voted["sub_answers"],
            max_mean_terminal=result["memory"]["max_mean_terminal"]["sub_answers"],
        )
    except Exception as error:
        error_text = f"{type(error).__name__}: {error}"
        row.update(pred=None, error=error_text, traceback=traceback.format_exc()[-1500:])
    finally:
        if session is not None:
            try:
                row["trace"] = session.finalize(result, error_text)
            except Exception as trace_error:
                row["trace_error"] = f"{type(trace_error).__name__}: {trace_error}"

    after = model.stats
    row.update(
        seconds=round(time.time() - start, 1),
        requests=after["requests"] - before["requests"],
        failed_requests=after["failed"] - before["failed"],
        prompt_tokens=after["prompt_tokens"] - before["prompt_tokens"],
        completion_tokens=after["completion_tokens"] - before["completion_tokens"],
    )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run mctsv8_a baseline on MATH500 Level 5")
    parser.add_argument("--model", choices=["deepseek", "qwen30b"], required=True, help="Model to use")
    parser.add_argument("--rollouts", type=int, default=6, help="MCTS rollouts (default: 6)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel workers (default: 8)")
    parser.add_argument("--data", default=None, help="Dataset path")
    parser.add_argument("--out", default=None, help="Output directory")
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--max-rps", type=float, default=100)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--retries", type=int, default=10)
    parser.add_argument("--no-trace", action="store_true", help="Disable tree recording")
    args = parser.parse_args()

    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    if args.data is None:
        args.data = str(ROOT / "data" / "math500_level5.json")
    if args.out is None:
        args.out = str(ROOT / "newoutputs" / f"math500_level5_mctsv8_a_{args.model}_r{args.rollouts}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trees_dir = None if args.no_trace else out / "trees"
    if trees_dir is not None:
        trees_dir.mkdir(exist_ok=True)
        tracing.install(v8_module)

    records = load_records(args.data)

    # Load LLM config
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / f"{args.model}.yaml")
    llm_cfg.max_concurrency = args.max_concurrency
    llm_cfg.max_rps = args.max_rps
    llm_cfg.max_workers = max(llm_cfg.max_workers, args.max_concurrency)
    llm_cfg.timeout = args.timeout
    llm_cfg.retries = args.retries

    # Load prompt method config
    pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / f"{PROMPT_METHOD}.yaml")
    pm_cfg.mcts_rollouts = args.rollouts

    if pm_cfg.prune_low_reward_nodes:
        raise SystemExit("mctsv8_a baseline must run without pruning")

    cfg = OmegaConf.create({"llm": llm_cfg, "prompt_method": pm_cfg, "reward_method": "self_consistency"})

    # Instantiate model based on choice
    if args.model == "deepseek":
        model = DeepSeek_Model(cfg.llm, cfg)
    else:  # qwen30b
        model = Qwen30B_Model(cfg.llm, cfg)

    # Write config
    (out / "config.json").write_text(json.dumps({
        "method": PROMPT_METHOD,
        "dataset": "math500_level5",
        "data_file": args.data,
        "n_questions": len(records),
        "model": args.model,
        "model_id": model.model_id,
        "llm": OmegaConf.to_container(llm_cfg),
        "prompt_method": OmegaConf.to_container(pm_cfg),
        "question_workers": args.workers,
        "description": f"mctsv8_a baseline on MATH500 Level 5 with {args.model}",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    results_path = out / "results.jsonl"
    done = load_done(results_path)
    todo = [r for r in records if str(r["id"]) not in done]

    print(f"="*70)
    print(f"Running mctsv8_a baseline on MATH500 Level 5")
    print(f"Model: {args.model}")
    print(f"Total problems: {len(records)}")
    print(f"Rollouts: {args.rollouts}")
    print(f"Workers: {args.workers}")
    print(f"="*70)
    print(f"Status: {len(records)} total, {len(done)} done, {len(todo)} to run")
    print(f"model={model.model_id} rollouts={pm_cfg.mcts_rollouts}")
    print(f"Output: {out}", flush=True)

    t0 = time.time()
    rows = list(done.values())

    def run_one(record):
        row = solve(record, model, cfg, trees_dir)
        with open(results_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = "ERR" if row.get("error") else "OK "
        print(f"[{mark}] id={row['id']} pred={row.get('pred')!r} gold={row['gold']!r} "
              f"{row['seconds']}s", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows += list(pool.map(run_one, todo))

    rows.sort(key=lambda r: str(r["id"]))
    answered = [r for r in rows if not r.get("error")]
    summary = {
        "method": PROMPT_METHOD,
        "model": args.model,
        "dataset": "math500_level5",
        "rollouts": pm_cfg.mcts_rollouts,
        "questions": len(rows),
        "errors": len(rows) - len(answered),
        "wall_seconds_this_run": round(time.time() - t0, 1),
        "prompt_tokens": model.stats["prompt_tokens"],
        "completion_tokens": model.stats["completion_tokens"],
        "total_requests": model.stats["requests"],
        "total_failed_requests": model.stats["failed"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'='*70}")
    print(f"mctsv8_a Results on MATH500 Level 5 ({args.model}):")
    print(f"  Questions: {len(rows)}")
    print(f"  Errors: {len(rows) - len(answered)}")
    print(f"{'='*70}")
    print(f"Output saved to: {out}")
