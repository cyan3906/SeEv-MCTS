"""Run v5.2 on v5.1's wrong problems to test quality-guided search improvements.

Usage:
    python scripts/run_v5_2_wrong_only.py

This script:
- Only runs the 13 problems that v5.1 got wrong
- Uses the new v5.2 quality-guided search
- Saves results to newoutputs/aime2026_vpw_v5_2_wrong_only/
- Allows direct comparison with v5.1 results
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from omegaconf import OmegaConf  # noqa: E402

from mllms.deepseek_model import DeepSeek_Model  # noqa: E402
from prompt_methods.mctsv8_vpw_v5_2 import chartqa_mcts as v52_entry  # noqa: E402
import math500_grade  # noqa: E402
from prompt_methods.mctsv8_vpw_v5.mcts import AdaptiveGapVPWMCTS  # noqa: E402

# v5.1 错误的题目ID
WRONG_IDS = [10, 11, 12, 14, 15, 18, 21, 22, 23, 26, 27, 28, 29]

PROMPT_METHOD = "mctsv8_vpw_v5_2"
_ENTRY = lambda *a, **k: v52_entry.mcts_forward_vpw_v5_2(*a, **k)  # noqa: E731

DATASETS = {
    "aime2026": ROOT / "data" / "AIME2026" / "aime2026.jsonl",
}


def num(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, 6) if math.isfinite(value) else None


def load_records(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    records = [{"id": r["id"], "problem": r["problem"], "gold": str(r["answer"])} for r in rows]
    if len({str(r["id"]) for r in records}) != len(records):
        raise ValueError("duplicate question ids")
    return records


def last_int(text):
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


# ---------------------------------------------------------------- rollout wrapper
_orig_rollout = AdaptiveGapVPWMCTS.rollout


def _all_nodes(mcts):
    """Every node known to the search: tree nodes plus hidden reserve candidates."""
    seen, order, stack = set(), [], [mcts.root]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        order.append(node)
        stack.extend(reversed(list(mcts.children.get(node, []))))
        stack.extend(reversed(list(getattr(node, "reserve_pool", None) or [])))
    return order


def _observed_rollout(self, node):
    if not hasattr(self, "_obs"):
        self._obs = {"idx": 0, "created": {}, "visits": {}, "lastN": {}, "usage": []}
    obs = self._obs
    obs["idx"] += 1
    model = getattr(self.root, "model", None)
    before = model.usage_snapshot() if model else None
    t0 = time.time()
    result = _orig_rollout(self, node)
    for n in _all_nodes(self):
        obs["created"].setdefault(n, obs["idx"] if n is not self.root else 0)
        if self.N.get(n, 0) > obs["lastN"].get(n, 0):
            obs["visits"].setdefault(n, []).append(obs["idx"])
        obs["lastN"][n] = self.N.get(n, 0)
    obs["usage"].append({
        "rollout": obs["idx"], "seconds": round(time.time() - t0, 1),
        "usage": usage_delta(model.usage_snapshot(), before) if model else None,
    })
    return result


AdaptiveGapVPWMCTS.rollout = _observed_rollout


# ---------------------------------------------------------------- tree export
def export_tree(mcts, final):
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
            "r0": num(node.r0), "r1": num(node.r1),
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
            # v5.2 specific fields
            "v52_quality_gap": getattr(node, "v52_quality_gap", None),
            "diversity_reason": getattr(node, "diversity_reason", None),
        })
        for i, child in enumerate(visible):
            walk(child, f"{node_id}.{i}", node_id, "normal")
        for i, child in enumerate(hidden):
            walk(child, f"{node_id}.r{i}", node_id, "reserve_hidden")

    walk(mcts.root, "0", None, "root")
    return {
        "rollouts": obs["idx"], "w_exp": mcts.w_exp,
        "aggr_reward": mcts.aggr_reward, "aggr_child": mcts.aggr_child,
        "rollout_usage": obs["usage"], "nodes": nodes, "final": final,
    }


def _node_path_id(mcts, node):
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


def _solve(record, tree_path, model, cfg):
    return _ENTRY(record["problem"], None, tree_path.exists(), str(tree_path), model, cfg, None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run v5.2 on v5.1's wrong problems")
    p.add_argument("--out", default=None, help="output directory (default: newoutputs/aime2026_vpw_v5_2_wrong_only)")
    p.add_argument("--data", default=None, help="dataset path (default: data/AIME2026/aime2026.jsonl)")
    p.add_argument("--rollouts", type=int, default=2, help="MCTS rollouts (default: 2)")
    p.add_argument("--max-concurrency", type=int, default=16)
    p.add_argument("--max-rps", type=int, default=100)
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--retries", type=int, default=4)
    args = p.parse_args()

    if args.data is None:
        args.data = str(DATASETS["aime2026"])
    if args.out is None:
        args.out = str(ROOT / "newoutputs" / "aime2026_vpw_v5_2_wrong_only")

    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    out = Path(args.out)
    trees_dir = out / "trees"
    trees_dir.mkdir(parents=True, exist_ok=True)

    # Load all records, then filter to only wrong IDs
    all_records = load_records(args.data)
    records = [r for r in all_records if r["id"] in WRONG_IDS]

    print(f"="*60)
    print(f"Running v5.2 on v5.1's {len(WRONG_IDS)} wrong problems")
    print(f"Wrong IDs: {WRONG_IDS}")
    print(f"="*60)

    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / "deepseek.yaml")
    llm_cfg.max_concurrency = args.max_concurrency
    llm_cfg.max_rps = args.max_rps
    llm_cfg.max_workers = max(llm_cfg.max_workers, args.max_concurrency)
    llm_cfg.timeout = args.timeout
    llm_cfg.retries = args.retries

    pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / f"{PROMPT_METHOD}.yaml")
    pm_cfg.mcts_rollouts = args.rollouts

    cfg = OmegaConf.create({"llm": llm_cfg, "prompt_method": pm_cfg, "reward_method": "self_consistency"})
    model = DeepSeek_Model(cfg.llm, cfg)

    (out / "config.json").write_text(json.dumps({
        "method": PROMPT_METHOD,
        "dataset": "aime2026",
        "data_file": args.data,
        "n_questions": len(records),
        "wrong_ids_from_v5_1": WRONG_IDS,
        "model_id": model.model_id,
        "llm": OmegaConf.to_container(llm_cfg),
        "prompt_method": OmegaConf.to_container(pm_cfg),
        "description": "v5.2 quality-guided search on v5.1's wrong problems",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    results_path = out / "results.jsonl"
    done = {}
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    done[str(row["id"])] = row

    todo = [r for r in records if str(r["id"]) not in done]
    print(f"Status: {len(records)} total, {len(done)} done, {len(todo)} to run")
    print(f"model={model.model_id} rollouts={pm_cfg.mcts_rollouts}")
    print(f"Output: {out}", flush=True)

    t_all = time.time()
    rows = list(done.values())

    def run_one(record):
        qid = str(record["id"])
        tree_path = trees_dir / f"{qid}.pkl"
        before, t0 = model.usage_snapshot(), time.time()
        row = {"id": record["id"], "question": record["problem"], "gold": record["gold"]}
        try:
            res = _solve(record, tree_path, model, cfg)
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
            row.update({
                "pred": res["response"],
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

        pred_int = last_int(row.get("pred"))
        gold_int = last_int(row["gold"])
        row["correct"] = pred_int == gold_int if pred_int is not None and gold_int is not None else False

        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        status = "✓" if row["correct"] else ("✗" if not row.get("error") else "ERROR")
        print(f"[{status}] ID {row['id']:2d}: pred={pred_int}, gold={gold_int}, {row['seconds']}s", flush=True)
        return row

    # Run sequentially for now (can parallelize later)
    for record in todo:
        try:
            row = run_one(record)
            rows.append(row)
        except KeyboardInterrupt:
            print("\n[interrupted]", flush=True)
            break
        except Exception as exc:
            print(f"[error] ID {record['id']}: {exc}", flush=True)
            traceback.print_exc()

    # Summary
    rows = sorted(rows, key=lambda r: r["id"])
    correct = sum(1 for r in rows if r.get("correct"))
    errors = sum(1 for r in rows if r.get("error"))

    summary = {
        "method": PROMPT_METHOD,
        "dataset": "aime2026_wrong_only",
        "wrong_ids_from_v5_1": WRONG_IDS,
        "rollouts": pm_cfg.mcts_rollouts,
        "questions": len(rows),
        "errors": errors,
        "correct": correct,
        "accuracy": correct / len(rows) if rows else 0,
        "wall_seconds_this_run": round(time.time() - t_all, 1),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in rows),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in rows),
        "requests": sum(r.get("requests", 0) for r in rows),
        "failed_requests": sum(r.get("failed_requests", 0) for r in rows),
    }

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'='*60}")
    print(f"v5.2 Results on v5.1's Wrong Problems:")
    print(f"  Correct: {correct}/{len(rows)} ({100*correct/len(rows):.1f}%)")
    print(f"  Errors: {errors}")
    print(f"  v5.1 baseline: 0/{len(WRONG_IDS)} (0%)")
    print(f"  Improvement: +{correct} problems fixed!")
    print(f"{'='*60}")
    print(f"Output saved to: {out}")
