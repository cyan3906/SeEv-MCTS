"""Run v5.7.4 on AIME 2026 with qwen30b - Integration of v5.7.2 (B-type) + v5.7.3 (Type C geometry).

AIME 2026 is a 30-question high-difficulty math competition dataset.
Answers are integers from 0-999.

v5.7.4: Integration of:
  - v5.7.2: B-type (symbolic algebra) handling with sympy, self-verification, per-type retries
  - v5.7.3: Type C (geometry/spatial) pipeline with condition list, modeling fork, back-substitution

Output: config.json, results.jsonl, summary.json, trees/ (pkl, trace, tree.json).

Usage:
    python scripts/run_v5_7_4_aime2026.py --rollouts 6 --workers 16
    python scripts/run_v5_7_4_aime2026.py --rollouts 6 --workers 8 --ids 1,6,16,24,26
"""
import argparse
import json
import math
import pickle
import re
import sys
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from omegaconf import OmegaConf  # noqa: E402

from mllms.qwen30b_model import Qwen30B_Model  # noqa: E402
from prompt_methods.mctsv8_vpw_v5_7_4 import chartqa_mcts as v574_mcts  # noqa: E402
from prompt_methods.mctsv8_vpw_v5.mcts import AdaptiveGapVPWMCTS  # noqa: E402


def num(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, 6) if math.isfinite(value) else None


def load_records(path):
    """Load AIME2026 dataset from jsonl."""
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    records = [{"id": r["id"], "problem": r["problem"], "gold": str(r["answer"])} for r in rows]
    if len({str(r["id"]) for r in records}) != len(records):
        raise ValueError("duplicate question ids")
    return records


def last_int(text):
    """Extract last integer from text for AIME grading."""
    if text is None:
        return None
    found = re.findall(r"-?\d+", str(text).replace(",", ""))
    return int(found[-1]) if found else None


def usage_delta(after, before):
    out = {}
    for key, value in after.items():
        if isinstance(value, dict):
            out[key] = usage_delta(value, before.get(key, {}))
        elif isinstance(value, (int, float)):
            out[key] = value - before.get(key, 0)
    return out


def _node_path_id(mcts, node):
    """Return a unique path identifier for each node."""
    path = []
    while node and node is not mcts.root:
        parent = node.parent
        if parent:
            children = list(mcts.children.get(parent, []))
            if node in children:
                path.append(str(children.index(node)))
            else:
                reserve = list(getattr(parent, "reserve_pool", None) or [])
                if node in reserve:
                    path.append(f"r{reserve.index(node)}")
        node = parent
    return "0." + ".".join(reversed(path)) if path else "0"


def export_tree(mcts, final):
    """Export the MCTS tree structure."""
    obs = getattr(mcts, "_obs", {"created": {}, "visits": {}, "usage": []})
    nodes, ids = [], {}

    def walk(node, node_id, parent_id, status):
        ids[node] = node_id
        visible = list(mcts.children.get(node, []))
        hidden = list(getattr(node, "reserve_pool", None) or [])
        nodes.append({
            "id": node_id, "parent": parent_id, "depth": node.depth, "status": status,
            "source": getattr(node, "generation_source", "normal"),
            "solver_type": getattr(node, "solver_type", None),
            "best_normal_score": getattr(node, "v51_best_normal_score", None),
            "code_check": getattr(node, "code_check", None),
            "created_at_rollout": obs["created"].get(node),
            "visit_rollouts": obs["visits"].get(node, []),
            "question": node.sub_questions[-1] if node.sub_questions else None,
            "answer": node.sub_answers[-1] if node.sub_answers else None,
            "r0": num(getattr(node, "r0", None)), "r1": num(getattr(node, "r1", None)),
            "prior": num(getattr(node, "reward", None)),
            "N": mcts.N.get(node, 0), "Q": num(mcts.Q.get(node)),
            "mean": num(mcts.Q[node] / mcts.N[node]) if mcts.N.get(node) else None,
            "search_reward": num(getattr(node, "_search_reward", None)),
            "is_terminal": node.is_terminal,
            "expanded": node in mcts.children,
            "normal_gap": getattr(node, "v41_normal_gap", None),
            "diversity_forced": getattr(node, "v41_diversity_forced", False),
            "forced_selection_count": getattr(node, "v41_forced_selection_count", 0),
            "children": [f"{node_id}.{i}" for i in range(len(visible))],
            "hidden_reserve": [f"{node_id}.r{i}" for i in range(len(hidden))],
            "v52_quality_gap": getattr(node, "v52_quality_gap", None),
            "diversity_reason": getattr(node, "diversity_reason", None),
        })
        for i, child in enumerate(visible):
            walk(child, f"{node_id}.{i}", node_id, "normal")
        for i, child in enumerate(hidden):
            walk(child, f"{node_id}.r{i}", node_id, "reserve_hidden")

    walk(mcts.root, "0", None, "root")
    return {
        "rollouts": obs.get("idx", 0), "w_exp": mcts.w_exp,
        "aggr_reward": mcts.aggr_reward, "aggr_child": mcts.aggr_child,
        "rollout_usage": obs.get("usage", []), "nodes": nodes, "final": final,
    }


def _solve(record, tree_path, model, cfg, entry_func):
    """Execute MCTS solving for one problem."""
    res = entry_func(
        record["problem"],
        None,
        tree_path.exists(),
        str(tree_path),
        model,
        cfg,
        None
    )
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run v5.7.4 (B-type + Type C geometry) on AIME 2026")
    p.add_argument("--model", choices=["qwen30b"], default="qwen30b")
    p.add_argument("--out", default=None, help="output directory")
    p.add_argument("--data", default=None, help="dataset path")
    p.add_argument("--rollouts", type=int, default=6, help="MCTS rollouts (default: 6)")
    p.add_argument("--max-concurrency", type=int, default=16)
    p.add_argument("--max-rps", type=int, default=100)
    p.add_argument("--timeout", type=float, default=90)
    p.add_argument("--retries", type=int, default=10)
    p.add_argument("--workers", type=int, default=16, help="number of parallel workers (default: 16)")
    p.add_argument("--ids", default=None, help="comma-separated problem ids to run, e.g. 1,6,16,24,26")
    args = p.parse_args()

    if args.data is None:
        args.data = str(ROOT / "data" / "AIME2026" / "aime2026.jsonl")
    if args.out is None:
        args.out = str(ROOT / "newoutputs" / f"aime2026_vpw_v5_7_4_{args.model}_r{args.rollouts}")

    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    out = Path(args.out)
    trees_dir = out / "trees"
    trees_dir.mkdir(parents=True, exist_ok=True)

    # Load all problems
    records = load_records(args.data)
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        records = [r for r in records if str(r["id"]) in wanted]

    print(f"="*70)
    print(f"Running v5.7.4 (B-type + Type C geometry) on AIME 2026")
    print(f"Model: {args.model}")
    print(f"Total problems: {len(records)}")
    print(f"Rollouts: {args.rollouts}")
    print(f"Workers: {args.workers}")
    print(f"="*70)

    # Setup model and entry function
    PROMPT_METHOD = "mctsv8_vpw_v5_7_4"
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / "qwen30b.yaml")
    model_class = Qwen30B_Model
    entry_func = lambda *a, **k: v574_mcts.mcts_forward_vpw_v5_6(*a, **k)  # v5.7.4's entry point

    llm_cfg.max_concurrency = args.max_concurrency
    llm_cfg.max_rps = args.max_rps
    llm_cfg.max_workers = max(llm_cfg.max_workers, args.max_concurrency)
    llm_cfg.timeout = args.timeout
    llm_cfg.retries = args.retries

    pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / f"{PROMPT_METHOD}.yaml")
    pm_cfg.mcts_rollouts = args.rollouts

    cfg = OmegaConf.create({"llm": llm_cfg, "prompt_method": pm_cfg, "reward_method": "self_consistency"})
    model = model_class(cfg.llm, cfg)

    (out / "config.json").write_text(json.dumps({
        "method": PROMPT_METHOD,
        "dataset": "aime2026",
        "data_file": args.data,
        "n_questions": len(records),
        "model": args.model,
        "model_id": model.model_id,
        "llm": OmegaConf.to_container(llm_cfg),
        "prompt_method": OmegaConf.to_container(pm_cfg),
        "description": "v5.7.4 on AIME 2026: Integration of v5.7.2 (B-type sympy+self-check) + v5.7.3 (Type C geometry pipeline)",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    results_path = out / "results.jsonl"
    done = {}
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                # Only mark as done if no error
                if not row.get("error"):
                    done[str(row["id"])] = row

    # Filter todo
    todo = [r for r in records if str(r["id"]) not in done]
    print(f"Status: {len(records)} total, {len(done)} done, {len(todo)} to run")
    print(f"model={model.model_id} rollouts={pm_cfg.mcts_rollouts}")
    print(f"Output: {out}", flush=True)

    t_all = time.time()
    rows = list(done.values())

    # Thread-safe write lock
    import threading
    write_lock = threading.Lock()

    def run_one(record):
        qid = str(record["id"])
        tree_path = trees_dir / f"{qid}.pkl"
        before, t0 = model.usage_snapshot(), time.time()
        row = {"id": record["id"], "question": record["problem"], "gold": record["gold"]}
        try:
            res = _solve(record, tree_path, model, cfg, entry_func)
            mcts, root = res["mcts"], res["root"]
            terminals = mcts.max_vote_terminal(root)
            final = {
                "response": res["response"],
                "raw_response": res["raw_response"],
                "answer_extract_status": res["answer_extract_status"],
                "valid_vote_count": res["memory"]["max_vote_terminal"]["valid_vote_count"],
                "excluded_vote_count": res["memory"]["max_vote_terminal"]["excluded_vote_count"],
                "answer_extractions": res["memory"]["max_vote_terminal"]["answer_extractions"],
                "vote_terminals": [
                    {"node": _node_path_id(mcts, n), "value": num(v), "answer": n.sub_answers[-1]}
                    for n, v in terminals
                ],
            }
            tree = export_tree(mcts, final)
            (trees_dir / f"{qid}.tree.json").write_text(
                json.dumps(tree, ensure_ascii=False), encoding="utf-8"
            )
            for path, obj in ((tree_path, root), (trees_dir / f"{qid}mcts.pkl", mcts)):
                try:
                    with open(path, "wb") as handle:
                        pickle.dump(obj, handle)
                except Exception as exc:
                    print(f"[warn] pickle {path.name}: {type(exc).__name__}: {exc}", flush=True)

            final_answer = res["response"]
            row.update({
                "pred": final_answer,
                "raw_response": res["raw_response"],
                "answer_extract_status": res["answer_extract_status"],
                "valid_votes": final["valid_vote_count"],
                "excluded_votes": final["excluded_vote_count"],
                "terminal_answers": res["memory"]["max_vote_terminal"]["sub_answers"],
                "error": None,
            })
        except Exception as exc:
            row.update({
                "pred": None,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1500:],
            })

        usage = usage_delta(model.usage_snapshot(), before)
        gen = usage.get("by_kind", {}).get("generation", {})
        rew = usage.get("by_kind", {}).get("reward", {})
        row.update({
            "seconds": round(time.time() - t0, 1),
            "requests": usage.get("requests", 0),
            "failed_requests": usage.get("failed", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "generation_prompt_tokens": gen.get("prompt_tokens", 0),
            "reward_prompt_tokens": rew.get("prompt_tokens", 0),
            "reward_completion_tokens": rew.get("completion_tokens", 0),
            "generation_requests": gen.get("requests", 0),
            "reward_requests": rew.get("requests", 0),
        })

        # AIME grading: extract last integer
        pred_int = last_int(row.get("pred"))
        gold_int = last_int(row["gold"])
        row["correct"] = pred_int == gold_int if pred_int is not None and gold_int is not None else False

        with write_lock:
            with open(results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        status = "OK" if row["correct"] else ("X" if not row.get("error") else "ERROR")
        print(f"[{status}] {qid}: pred={pred_int}, gold={gold_int}, {row['seconds']}s", flush=True)
        return row

    # Run with ThreadPoolExecutor for parallelism
    print(f"Running with {args.workers} parallel workers...")
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_one, record): record for record in todo}
        completed = 0
        for future in as_completed(futures):
            try:
                row = future.result()
                rows.append(row)
                completed += 1
                print(f"Progress: {completed}/{len(todo)} completed", flush=True)
            except KeyboardInterrupt:
                print("\n[interrupted]", flush=True)
                executor.shutdown(wait=False, cancel_futures=True)
                break
            except Exception as exc:
                record = futures[future]
                print(f"[error] ID {record['id']}: {exc}", flush=True)
                traceback.print_exc()

    # Summary
    rows = sorted(rows, key=lambda r: r["id"])
    correct = sum(1 for r in rows if r.get("correct"))
    errors = sum(1 for r in rows if r.get("error"))

    summary = {
        "method": PROMPT_METHOD,
        "model": args.model,
        "dataset": "aime2026",
        "n_questions": len(records),
        "correct": correct,
        "errors": errors,
        "accuracy": round(correct / len(rows), 4) if rows else 0,
        "total_seconds": round(time.time() - t_all, 1),
        "avg_seconds_per_question": round((time.time() - t_all) / len(rows), 1) if rows else 0,
        "total_requests": sum(r.get("requests", 0) for r in rows),
        "total_prompt_tokens": sum(r.get("prompt_tokens", 0) for r in rows),
        "total_completion_tokens": sum(r.get("completion_tokens", 0) for r in rows),
        "avg_requests": round(sum(r.get("requests", 0) for r in rows) / len(rows), 1) if rows else 0,
        "avg_prompt_tokens": round(sum(r.get("prompt_tokens", 0) for r in rows) / len(rows), 1) if rows else 0,
        "avg_completion_tokens": round(sum(r.get("completion_tokens", 0) for r in rows) / len(rows), 1) if rows else 0,
    }

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'='*70}")
    print(f"Results Summary:")
    print(f"  Accuracy: {correct}/{len(rows)} = {summary['accuracy']:.2%}")
    print(f"  Errors: {errors}")
    print(f"  Total time: {summary['total_seconds']}s")
    print(f"  Avg time per question: {summary['avg_seconds_per_question']}s")
    print(f"  Avg requests: {summary['avg_requests']}")
    print(f"  Output: {out}")
    print(f"{'='*70}")
