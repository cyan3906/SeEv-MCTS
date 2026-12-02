"""Run VPW (mctsv8_vpw) on the first N GSM8K questions with DeepSeek as generator + reward model.

    .venv/Scripts/python.exe -u scripts/run_vpw_gsm8k.py --n 10

Output layout (method/dataset):  outputs/mctsv8_vpw/gsm8k/
    config.json     exact settings of the run (no secrets)
    results.jsonl   one line per finished question (appended immediately -> resumable)
    summary.json    accuracy, requests, tokens, time, rate-limiter stats

Re-running skips questions already present in results.jsonl without an error.
"""
import argparse
import json
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from mllms.deepseek_model import DeepSeek_Model  # noqa: E402
from prompt_methods.mctsv8_vpw.chartqa_mcts import mcts_forward_vpw  # noqa: E402

METHOD, DATASET = "mctsv8_vpw", "gsm8k"


def to_number(text):
    """'3,431,580' / '$72.' / 'The answer is 72' -> float, else None."""
    if text is None:
        return None
    cleaned = str(text).replace(",", "").replace("$", "")
    try:
        return float(cleaned.strip().rstrip("."))
    except ValueError:
        found = re.findall(r"-?\d+\.?\d*", cleaned)
        return float(found[-1]) if found else None


def is_correct(pred, gold):
    p, g = to_number(pred), to_number(gold)
    return p is not None and g is not None and abs(p - g) < 1e-6


def load_records(paths):
    """Normalise to {id, problem, solution}. Ids must be unique across all files."""
    records = []
    for path in map(Path, paths):
        text = path.read_text(encoding="utf-8")
        raw = json.loads(text) if path.suffix == ".json" else [
            json.loads(line) for line in text.splitlines() if line.strip()]
        tag = path.stem.split("-")[-1] if len(paths) > 1 else ""  # aime2025-I.jsonl -> I
        for index, item in enumerate(raw, start=1):
            problem = item.get("problem", item.get("question"))
            solution = item.get("solution", item.get("answer"))
            if not problem or solution is None:
                raise ValueError(f"{path.name} record {index} lacks problem/question or solution/answer")
            record_id = item.get("id", f"{tag}-{index}" if tag else index)
            records.append({"id": record_id, "problem": problem, "solution": str(solution)})
    ids = [str(r["id"]) for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate question ids across input files")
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


def solve(record, model, cfg):
    """Run VPW on one question and return a JSON-serialisable result row."""
    before = dict(model.stats)
    start = time.time()
    row = {"id": record["id"], "question": record["problem"], "gold": record["solution"]}
    try:
        result = mcts_forward_vpw(record["problem"], None, False, None, model, cfg, embedding_model=None)
        voted = result["memory"]["max_vote_terminal"]
        audit = result["memory"]["vpw_tree_audit"]
        stages = {}
        for node in audit:
            stages[str(node["search_stage"])] = stages.get(str(node["search_stage"]), 0) + 1
        row.update(
            pred=result["response"],
            correct=is_correct(result["response"], record["solution"]),
            answer_extract_status=result["answer_extract_status"],
            valid_votes=voted["valid_vote_count"],
            excluded_votes=voted["excluded_vote_count"],
            terminal_answers=voted["sub_answers"],
            tree_nodes=len(audit),
            tree_nodes_by_stage=stages,
            reserve_opened=sum(n["reserve_opened_count"] for n in audit),
            max_depth=max(n["depth"] for n in audit),
        )
    except Exception as error:
        row.update(pred=None, correct=False, error=f"{type(error).__name__}: {error}",
                   traceback=traceback.format_exc()[-1500:])
    after = model.stats  # approximate per-question deltas when questions run one at a time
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
    parser.add_argument("--n", type=int, default=10, help="first N questions (after concatenating files)")
    parser.add_argument("--dataset", default=DATASET, help="name used for the output folder")
    parser.add_argument("--data", nargs="+", default=[str(ROOT / "data" / "test_seed42_n300.json")],
                        help=".json list or .jsonl; accepts problem/solution or question/answer fields")
    parser.add_argument("--out", default=None, help="default: outputs/mctsv8_vpw/<dataset>")
    parser.add_argument("--rollouts", type=int, default=None, help="default: value in mctsv8_vpw.yaml (8)")
    parser.add_argument("--max-concurrency", type=int, default=16, help="in-flight HTTP requests")
    parser.add_argument("--max-rps", type=float, default=0, help="request starts per second (0 = unlimited)")
    parser.add_argument("--question-workers", type=int, default=1, help="questions solved in parallel")
    args = parser.parse_args()

    out = Path(args.out) if args.out else ROOT / "outputs" / METHOD / args.dataset
    out.mkdir(parents=True, exist_ok=True)

    records = load_records(args.data)[: args.n]
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / "deepseek.yaml")
    llm_cfg.max_concurrency = args.max_concurrency
    llm_cfg.max_rps = args.max_rps
    llm_cfg.max_workers = max(llm_cfg.max_workers, args.max_concurrency)
    pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / "mctsv8_vpw.yaml")
    if args.rollouts is not None:
        pm_cfg.mcts_rollouts = args.rollouts
    cfg = OmegaConf.create({"llm": llm_cfg, "prompt_method": pm_cfg, "reward_method": "self_consistency"})

    model = DeepSeek_Model(cfg.llm, cfg)
    (out / "config.json").write_text(json.dumps({
        "method": METHOD, "dataset": args.dataset, "data_files": args.data, "n_questions": len(records),
        "model_id": model.model_id, "llm": OmegaConf.to_container(llm_cfg),
        "prompt_method": OmegaConf.to_container(pm_cfg),
        "question_workers": args.question_workers,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    results_path = out / "results.jsonl"
    done = load_done(results_path)
    todo = [r for r in records if str(r["id"]) not in done]
    print(f"{METHOD} on {args.dataset}: {len(records)} questions, {len(done)} already done, {len(todo)} to run")
    print(f"model={model.model_id} rollouts={pm_cfg.mcts_rollouts} depth={pm_cfg.decompose_question_num} "
          f"return_num={pm_cfg.return_num} max_concurrency={args.max_concurrency} max_rps={args.max_rps}", flush=True)

    t0 = time.time()
    rows = list(done.values())

    def run_one(record):
        row = solve(record, model, cfg)
        with open(results_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = "OK " if row["correct"] else ("ERR" if row.get("error") else "BAD")
        print(f"[{mark}] id={row['id']} pred={row.get('pred')!r} gold={row['gold']} "
              f"nodes={row.get('tree_nodes')} req={row['requests']} fail={row['failed_requests']} "
              f"{row['seconds']}s", flush=True)
        return row

    with ThreadPoolExecutor(max(1, args.question_workers)) as pool:
        rows += list(pool.map(run_one, todo))

    rows.sort(key=lambda r: str(r["id"]))
    answered = [r for r in rows if not r.get("error")]
    summary = {
        "method": METHOD, "dataset": args.dataset, "questions": len(rows), "errors": len(rows) - len(answered),
        "correct": sum(r["correct"] for r in rows),
        "accuracy": round(sum(r["correct"] for r in rows) / max(1, len(rows)), 4),
        "wall_seconds_this_run": round(time.time() - t0, 1),
        "avg_seconds_per_question": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 1),
        # global counters of THIS process (exact even with question_workers>1); a resumed run only
        # counts the questions it ran itself, so the totals can be lower than the rows suggest
        "total_requests": model.stats["requests"],
        "total_failed_requests": model.stats["failed"],
        "total_retries": model.stats["retries"],
        "prompt_tokens": model.stats["prompt_tokens"],
        "completion_tokens": model.stats["completion_tokens"],
        "avg_tree_nodes": round(sum(r.get("tree_nodes", 0) for r in answered) / max(1, len(answered)), 1),
        "unparsed_rewards": model.stats["unparsed_rewards"],
        "rate_limiter": model.limiter.snapshot(),
        "note": "per-row requests/tokens in results.jsonl overlap when question_workers>1; use these totals",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
