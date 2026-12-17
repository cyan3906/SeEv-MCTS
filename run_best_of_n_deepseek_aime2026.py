#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Best-of-N on AIME2026 with DeepSeek (iFlytek MaaS gateway).

* N values run one after another (--n 8 16); within one N, several PROBLEMS run in parallel
  (--parallel-problems), while the samples inside a problem are sequential (--workers-per-problem 1).
* Output: <out-root>/best_of_n/aime2026/deepseek/n<N>/
      config.json  results.jsonl (appended per problem, enables resume)  results.json  summary.json
* Re-running the same command skips problems already present in results.jsonl.

    python -I run_best_of_n_deepseek_aime2026.py --n 8 16 --parallel-problems 4
    python -I run_best_of_n_deepseek_aime2026.py --n 2 --ids 1 --out-name _smoke   # smoke test
"""
import argparse
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mllms.deepseek_model import DeepSeek_Model  # noqa: E402
from prompt_methods.best_of_n import best_of_n_forward  # noqa: E402
from prompt_methods.answer_utils import answers_match, extract_final_answer, _to_number  # noqa: E402
from prompt_methods.usage_utils import aggregate_usage, aggregate_diagnostics  # noqa: E402

DATA_FILE = ROOT / "data" / "AIME2026" / "aime2026.jsonl"


class LLMConfig:
    """Same sampling setup as the Qwen30B Best-of-N runs (run_best_of_n_auto.py)."""

    def __init__(self, args):
        self.name = "deepseek"
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.max_output_len = args.max_output_len
        self.reward_max_tokens = 16
        self.max_concurrency = args.parallel_problems * args.workers_per_problem
        self.max_workers = self.max_concurrency
        self.timeout = args.timeout
        self.retries = args.retries
        self.max_rps = 0
        self.rate_limit_retries = 8


def load_problems(ids=None):
    rows = [json.loads(line) for line in DATA_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if ids:
        wanted = {str(i) for i in ids}
        rows = [r for r in rows if str(r["id"]) in wanted]
    return rows


def predicted_number(answer_text):
    num = _to_number(answer_text)
    if num is None:
        num = _to_number(extract_final_answer(str(answer_text)))
    return num


def run_one(rec, n, model, args, lock, out_jsonl, counters):
    pid, problem, gold = rec["id"], rec["problem"], rec["answer"]
    t0 = time.time()
    tag = f"[N={n} id={pid}]"
    try:
        result = best_of_n_forward(
            query=problem, img_path="", model=model, n=n, temperature=args.temperature,
            max_workers=args.workers_per_problem, gold=str(gold),  # gold only for post-hoc pass@N
            verifier_max_chars=args.verifier_max_chars if args.verifier_max_chars > 0 else None,
        )
        elapsed = time.time() - t0
        pred = predicted_number(result.get("response", ""))
        row = {
            "id": pid, "problem": problem, "expected_answer": gold, "predicted_answer": pred,
            "is_correct": bool(answers_match(result.get("response", ""), gold)),
            "time_seconds": elapsed,
            "best_score": result.get("best_score"), "best_index": result.get("best_index"),
            "all_scores": result.get("all_scores"), "response": result.get("response"),
            "reasoning": result.get("reasoning"),
        }
        for key in (
            "n_valid_candidates", "n_failed_candidates", "all_answers", "answer_counts", "mean_score_by_answer",
            "verifier_is_correct_flags", "n_tied_best", "selected_is_majority", "majority_answer", "majority_votes",
            "failure_reasons", "n_truncated_candidates", "candidate_parse_modes", "n_verifier_default_scores",
            "n_verifier_truncated", "verifier_max_chars", "candidate_usage", "verification_usage", "token_usage",
            "timing", "pass_at_n", "selected_correct", "n_correct_candidates", "candidate_correct_flags",
            "all_candidates",
        ):
            row[key] = result.get(key)
    except Exception as exc:  # keep the other problems going
        traceback.print_exc()
        row = {
            "id": pid, "problem": problem, "expected_answer": gold, "predicted_answer": None,
            "is_correct": False, "time_seconds": time.time() - t0, "error": f"{type(exc).__name__}: {exc}",
        }
    with lock:
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counters["done"] += 1
        counters["correct"] += int(row["is_correct"])
        tok = (row.get("token_usage") or {}).get("total", {}).get("total_tokens")
        print(f"{tag} done in {row['time_seconds']:.0f}s  pred={row['predicted_answer']} gold={gold} "
              f"{'OK' if row['is_correct'] else 'WRONG'}  tokens={tok}  "
              f"[{counters['done']}/{counters['total']} done, {counters['correct']} correct]", flush=True)
    return row


def run_experiment(n, problems, model, args):
    out_dir = Path(args.out_root) / "best_of_n" / "aime2026" / "deepseek" / (args.out_name or f"n{n}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "results.jsonl"

    done_rows = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):  # failed problems are retried
                    done_rows[str(r["id"])] = r
        # rewrite without the errored rows so a retry does not leave duplicates behind
        with out_jsonl.open("w", encoding="utf-8") as f:
            for r in done_rows.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    todo = [p for p in problems if str(p["id"]) not in done_rows]

    config = {
        "method": "best_of_n", "n": n, "dataset": "aime2026", "data_file": str(DATA_FILE),
        "model": "deepseek", "model_id": model.model_id, "n_problems": len(problems),
        "parallel_problems": args.parallel_problems, "workers_per_problem": args.workers_per_problem,
        "temperature_generation": args.temperature, "temperature_verification": 0.3, "top_p": args.top_p,
        "max_output_len": args.max_output_len, "timeout": args.timeout, "retries": args.retries,
        "verifier_max_chars": args.verifier_max_chars, "started": datetime.now().isoformat(),
        "resumed_problems": len(done_rows),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'=' * 78}\nBest-of-N@{n} | DeepSeek | AIME2026 | {len(todo)} to run "
          f"({len(done_rows)} resumed) | {args.parallel_problems} problems in parallel\n-> {out_dir}\n{'=' * 78}",
          flush=True)

    lock = threading.Lock()
    counters = {"done": len(done_rows), "total": len(problems),
                "correct": sum(int(r["is_correct"]) for r in done_rows.values())}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.parallel_problems) as pool:
        futures = [pool.submit(run_one, rec, n, model, args, lock, out_jsonl, counters) for rec in todo]
        for fut in as_completed(futures):
            fut.result()
    wall = time.time() - t0

    rows = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows.sort(key=lambda r: int(r["id"]))
    (out_dir / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    correct = sum(int(r["is_correct"]) for r in rows)
    scores = [r["best_score"] for r in rows if r.get("best_score") is not None]
    summary = {
        "method": f"best_of_n_{n}", "model": "deepseek", "model_id": model.model_id, "dataset": "aime2026",
        "total_problems": len(rows), "correct": correct, "accuracy": correct / len(rows) if rows else 0,
        "errors": sum(1 for r in rows if r.get("error")),
        "wall_seconds_this_invocation": wall,
        "sum_problem_seconds": sum(r["time_seconds"] for r in rows),
        "avg_problem_seconds": sum(r["time_seconds"] for r in rows) / len(rows) if rows else 0,
        "avg_best_score": sum(scores) / len(scores) if scores else None,
        "token_usage": aggregate_usage(rows),
        "diagnostics": aggregate_diagnostics(rows),
        "model_counters_this_process": model.usage_snapshot(),
        "timestamp": datetime.now().isoformat(),
        "config": config,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBest-of-N@{n}: {correct}/{len(rows)} correct ({summary['accuracy']:.1%}), "
          f"pass@N={summary['diagnostics']['pass_at_n']}, tokens={summary['token_usage']['total_tokens']:,}, "
          f"wall={wall / 60:.1f} min\nsaved -> {out_dir}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[8, 16], help="N values, run one after another")
    ap.add_argument("--parallel-problems", type=int, default=4)
    ap.add_argument("--workers-per-problem", type=int, default=1)
    ap.add_argument("--ids", nargs="*", help="only these problem ids (smoke test)")
    ap.add_argument("--out-root", default=str(ROOT / "newoutputs"))
    ap.add_argument("--out-name", default=None, help="override the n<N> sub-folder name")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-output-len", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--retries", type=int, default=10)
    ap.add_argument("--verifier-max-chars", type=int, default=500, help="0 = verifier sees the full reasoning")
    args = ap.parse_args()

    problems = load_problems(args.ids)
    model = DeepSeek_Model(LLMConfig(args))
    print(f"model_id={model.model_id}  problems={len(problems)}  N={args.n}  "
          f"max_concurrency={model.max_concurrency}  max_tokens={model.max_output_len}  top_p={model.top_p}", flush=True)
    summaries = [run_experiment(n, problems, model, args) for n in args.n]
    print("\n=== all done ===")
    for s in summaries:
        print(f"  {s['method']}: {s['correct']}/{s['total_problems']} ({s['accuracy']:.1%})  "
              f"tokens={s['token_usage']['total_tokens']:,}")


if __name__ == "__main__":
    main()
