"""Run mctsv8 (baseline `mctsv8_a`: original MCTS, no pruning) on MATH-500 with DeepSeek.

    .venv/Scripts/python.exe -u scripts/run_mctsv8_math500.py --n 2 --out outputs/mctsv8_a/math500_level4_smoke
    .venv/Scripts/python.exe -u scripts/run_mctsv8_math500.py --n 128

Output layout (method/dataset):  outputs/mctsv8_a/math500_level4/
    config.json     exact settings of the run (no secrets)
    results.jsonl   one line per finished question (appended immediately -> resumable)
    trees/<id>.trace.jsonl / .tree.json / .tree.pkl   search recording per question (docs/mctsv8-tree-recording.md)
    summary.json    requests, tokens, time, rate-limiter stats (no accuracy: answers are graded later)

Re-running skips questions already present in results.jsonl without an error.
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
from prompt_methods.mctsv8 import chartqa_mcts as v8_module  # noqa: E402
from prompt_methods.mctsv8 import tracing  # noqa: E402
from prompt_methods.mctsv8.chartqa_mcts import mcts_forward_v8  # noqa: E402
from prompt_methods.mctsv8.utils_call import subquestion_prefix  # noqa: E402

PROMPT_METHOD = "mctsv8_a"
DATASET = "math500_level4"


def extract_sub_questions_and_answers_last_prefix(response, step):
    """Same as mctsv8.utils_call.extract_sub_questions_and_answers, but cut after the LAST occurrence of
    'Sub-question <step>:'. The DeepSeek gateway has no real assistant-prefix continuation and repeats the
    prefix ('Sub-question 1:Sub-question 1: ...'); the original split(...)[1] then returns '' for both parts and
    every candidate is dropped. With a single occurrence the result is identical to the original."""
    prefix = subquestion_prefix.format(step=step, subquestion="").strip()
    parts = response.strip().rsplit(prefix, 1)
    if len(parts) < 2:
        return "", ""
    tail = parts[1]
    sub_question = tail.split("\n")[0].strip()
    sub_answer = re.sub(r"Answer \d+:", "", tail.split("\n")[-1].strip()).strip()
    return sub_question, sub_answer


# gen_fn looks the function up in the chartqa_mcts module namespace, so patch it there (method code stays untouched)
v8_module.extract_sub_questions_and_answers = extract_sub_questions_and_answers_last_prefix


def load_records(path):
    """data/math500_level*.json -> {id, problem, gold, subject, level}. Ids must be unique."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    records = []
    for item in raw:
        extra = item.get("extra_info", {})
        records.append({"id": item["id"], "problem": item["problem"], "gold": str(extra["answer"]),
                        "subject": extra.get("subject"), "level": extra.get("level")})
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
    """Run mctsv8 on one question and return a JSON-serialisable result row.

    With `trees_dir`, the whole search is recorded (see prompt_methods/mctsv8/tracing.py). The files are written
    in `finally`, so a failed search still leaves its partial tree and the rollouts that finished."""
    before = dict(model.stats)
    start = time.time()
    row = {"id": record["id"], "subject": record["subject"], "level": record["level"],
           "question": record["problem"], "gold": record["gold"]}
    session = None
    if trees_dir is not None:
        pm = cfg.prompt_method
        session = tracing.TraceSession(
            Path(trees_dir) / safe_name(record["id"]),
            {"id": record["id"], "question": record["problem"], "gold": record["gold"],
             "subject": record["subject"], "level": record["level"], "method": PROMPT_METHOD,
             "model_id": model.model_id, "rollouts": pm.mcts_rollouts, "tree_width": pm.tree_width,
             "return_num": pm.return_num, "decompose_question_num": pm.decompose_question_num,
             "prune_low_reward_nodes": pm.prune_low_reward_nodes},
            usage_fn=model.usage_snapshot)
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
            except Exception as trace_error:  # never lose the answer because the trace could not be written
                row["trace_error"] = f"{type(trace_error).__name__}: {trace_error}"
    after = model.stats  # per-question deltas are exact because questions run one at a time
    row.update(
        seconds=round(time.time() - start, 1),
        requests=after["requests"] - before["requests"],
        failed_requests=after["failed"] - before["failed"],
        prompt_tokens=after["prompt_tokens"] - before["prompt_tokens"],
        completion_tokens=after["completion_tokens"] - before["completion_tokens"],
    )
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2, help="first N questions")
    parser.add_argument("--dataset", default=DATASET, help="name used for the output folder")
    parser.add_argument("--data", default=str(ROOT / "data" / "math500_level4.json"))
    parser.add_argument("--out", default=None, help="default: outputs/mctsv8_a/<dataset>")
    parser.add_argument("--rollouts", type=int, default=8, help="MCTS rollouts per question")
    parser.add_argument("--max-concurrency", type=int, default=16, help="in-flight HTTP requests")
    parser.add_argument("--max-rps", type=float, default=0, help="request starts per second (0 = unlimited)")
    parser.add_argument("--use-system-proxy", action="store_true",
                        help="default: connect directly. The Windows system proxy (127.0.0.1:7897) is often not "
                             "running, and urllib silently routes every request through it")
    parser.add_argument("--timeout", type=float, default=30,
                        help="seconds before one HTTP request is abandoned (configs/llm/deepseek.yaml: 90). A request the "
                             "gateway never answers costs this long, so a short value limits the damage of stalls")
    parser.add_argument("--retries", type=int, default=4,
                        help="attempts per request before it counts as failed (configs/llm/deepseek.yaml: 10)")
    parser.add_argument("--no-trace", action="store_true",
                        help="do not record the search tree (default: write <out>/trees/<id>.trace.jsonl/.tree.json/.tree.pkl)")
    parser.add_argument("--question-workers", type=int, default=1, help="questions solved in parallel")
    parser.add_argument("--llm-config", default="deepseek", help="LLM config name (deepseek, qwen30b, etc.)")
    args = parser.parse_args()
    if not args.use_system_proxy:
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    out = Path(args.out) if args.out else ROOT / "outputs" / PROMPT_METHOD / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    trees_dir = None if args.no_trace else out / "trees"
    if trees_dir is not None:
        tracing.install(v8_module)

    records = load_records(args.data)[: args.n]
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / f"{args.llm_config}.yaml")
    llm_cfg.max_concurrency = args.max_concurrency
    llm_cfg.max_rps = args.max_rps
    llm_cfg.max_workers = max(llm_cfg.max_workers, args.max_concurrency)
    llm_cfg.timeout = args.timeout
    llm_cfg.retries = args.retries
    pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / f"{PROMPT_METHOD}.yaml")
    pm_cfg.mcts_rollouts = args.rollouts
    if pm_cfg.prune_low_reward_nodes:
        raise SystemExit("baseline must run without pruning (prune_low_reward_nodes must be False)")
    cfg = OmegaConf.create({"llm": llm_cfg, "prompt_method": pm_cfg, "reward_method": "self_consistency"})

    model = DeepSeek_Model(cfg.llm, cfg)
    (out / "config.json").write_text(json.dumps({
        "method": PROMPT_METHOD, "dataset": args.dataset, "data_file": args.data, "n_questions": len(records),
        "model_id": model.model_id, "llm": OmegaConf.to_container(llm_cfg),
        "prompt_method": OmegaConf.to_container(pm_cfg),
        "question_workers": args.question_workers,
        "runner_patches": ["extract_sub_questions_and_answers: cut after last prefix occurrence (gateway repeats prefix)",
                           "urllib direct connection (system proxy bypassed)" if not args.use_system_proxy else "system proxy",
                           "tree recording: prompt_methods/mctsv8/tracing.py" if trees_dir is not None else "tree recording off"],
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    results_path = out / "results.jsonl"
    done = load_done(results_path)
    todo = [r for r in records if str(r["id"]) not in done]
    print(f"{PROMPT_METHOD} on {args.dataset}: {len(records)} questions, {len(done)} already done, {len(todo)} to run")
    print(f"model={model.model_id} rollouts={pm_cfg.mcts_rollouts} depth={pm_cfg.decompose_question_num} "
          f"tree_width={pm_cfg.tree_width} return_num={pm_cfg.return_num} prune={pm_cfg.prune_low_reward_nodes} "
          f"max_concurrency={args.max_concurrency} max_rps={args.max_rps} timeout={args.timeout}s retries={args.retries}", flush=True)

    t0 = time.time()
    rows = list(done.values())

    def run_one(record):
        row = solve(record, model, cfg, trees_dir)
        with open(results_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = "ERR" if row.get("error") else "OK "
        print(f"[{mark}] id={row['id']} pred={row.get('pred')!r} gold={row['gold']!r} "
              f"req={row['requests']} fail={row['failed_requests']} out_tok={row['completion_tokens']} "
              f"{row['seconds']}s", flush=True)
        return row

    with ThreadPoolExecutor(max(1, args.question_workers)) as pool:
        rows += list(pool.map(run_one, todo))

    rows.sort(key=lambda r: str(r["id"]))
    answered = [r for r in rows if not r.get("error")]
    summary = {
        "method": PROMPT_METHOD, "dataset": args.dataset, "questions": len(rows), "errors": len(rows) - len(answered),
        "wall_seconds_this_run": round(time.time() - t0, 1),
        "avg_seconds_per_question": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 1),
        # global counters of THIS process; a resumed run only counts the questions it ran itself
        "total_requests": model.stats["requests"],
        "total_failed_requests": model.stats["failed"],
        "total_retries": model.stats["retries"],
        "prompt_tokens": model.stats["prompt_tokens"],
        "completion_tokens": model.stats["completion_tokens"],
        "unparsed_rewards": model.stats["unparsed_rewards"],
        "rate_limiter": model.limiter.snapshot(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
