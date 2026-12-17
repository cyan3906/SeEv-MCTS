"""Run mctsv8_vpw_v5 (adaptive diversity VPW) on AIME2026 with DeepSeek, recording nodes and rollouts.

    .venv/Scripts/python.exe -u scripts/run_vpw_v5_aime2026.py --n 1 --out newoutputs/aime2026_vpw_v5_smoke
    .venv/Scripts/python.exe -u scripts/run_vpw_v5_aime2026.py --rollouts 2

Search code is prompt_methods/mctsv8_vpw_v5 exactly as downloaded (not edited). This runner only:
  * builds the DeepSeek model and cfg (configs/prompt_method/mctsv8_vpw_v5.yaml, mcts_rollouts overridden),
  * wraps AdaptiveGapVPWMCTS.rollout to record which nodes each rollout created / visited and its token cost,
  * writes, per question, trees/<id>.trace.jsonl + .trace.txt (written by v5 itself), trees/<id>.tree.json
    (all nodes incl. hidden reserve candidates) and pickles trees/<id>.pkl, <id>mcts.pkl,
  * writes results.jsonl / summary.json / config.json like the earlier aime2026 run.
Grading: correct = last integer in the voted answer == gold integer.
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
from mllms.qwen30b_model import Qwen30B_Model  # noqa: E402
from prompt_methods.mctsv8_vpw_v5 import chartqa_mcts as v5_entry  # noqa: E402
from prompt_methods.mctsv8_vpw_v5_code import chartqa_mcts as v5code_entry  # noqa: E402
from prompt_methods.mctsv8_vpw_v5_1 import chartqa_mcts as v51_entry  # noqa: E402
from prompt_methods.mctsv8_vpw_v5_2 import chartqa_mcts as v52_entry  # noqa: E402
from prompt_methods.mctsv8_vpw_v5_2_qwen30b import chartqa_mcts as qwen30b_entry  # noqa: E402
from prompt_methods.mctsv8_vpw_v5_2_1_qwen30b import chartqa_mcts as v521_entry  # noqa: E402
from prompt_methods.mctsv8_vpw_v5_3_qwen30b import chartqa_mcts as v53_entry  # noqa: E402
from prompt_methods.mctsv8_vpw_v5_4_qwen30b import chartqa_mcts as v54qwen_entry  # noqa: E402
from prompt_methods.mctsv8_vpw_v5_4 import chartqa_mcts as v54_entry  # noqa: E402
import math500_grade  # noqa: E402
from prompt_methods.mctsv8_vpw_v5.mcts import AdaptiveGapVPWMCTS  # noqa: E402

PROMPT_METHOD = "mctsv8_vpw_v5"  # set from --method in main()
_ENTRY = lambda *a, **k: v5_entry.mcts_forward_vpw_v5(*a, **k)  # noqa: E731
# METHODS: (prompt_method_name, entry_function, output_suffix, llm_config_name)
METHODS = {
    "v5": ("mctsv8_vpw_v5", lambda *a, **k: v5_entry.mcts_forward_vpw_v5(*a, **k), "aime2026_vpw_v5", "deepseek"),
    "v5_code": ("mctsv8_vpw_v5_code", lambda *a, **k: v5code_entry.mcts_forward_vpw_v5_code(*a, **k),
                "aime2026_vpw_v5_code", "deepseek"),
    "v5_1": ("mctsv8_vpw_v5_1", lambda *a, **k: v51_entry.mcts_forward_vpw_v5_1(*a, **k), "vpw_v5_1", "deepseek"),
    "v5_2": ("mctsv8_vpw_v5_2", lambda *a, **k: v52_entry.mcts_forward_vpw_v5_2(*a, **k), "vpw_v5_2", "deepseek"),
    "v5_2_qwen30b": ("mctsv8_vpw_v5_2_qwen30b", lambda *a, **k: qwen30b_entry.mcts_forward_vpw_v5_2(*a, **k),
                     "aime2026_vpw_v5_2_qwen30b", "qwen30b"),
    "v5_2_1_qwen30b": ("mctsv8_vpw_v5_2_1_qwen30b", lambda *a, **k: v521_entry.mcts_forward_vpw_v5_2(*a, **k),
                       "vpw_v5_2_1_qwen30b", "qwen30b"),
    "v5_3_qwen30b": ("mctsv8_vpw_v5_3_qwen30b", lambda *a, **k: v53_entry.mcts_forward_vpw_v5_2(*a, **k),
                     "vpw_v5_3_qwen30b", "qwen30b"),
    "v5_3": ("mctsv8_vpw_v5_3", lambda *a, **k: v53_entry.mcts_forward_vpw_v5_3(*a, **k), "vpw_v5_3", "deepseek"),
    "v5_4": ("mctsv8_vpw_v5_4", lambda *a, **k: v54_entry.mcts_forward_vpw_v5_2(*a, **k), "vpw_v5_4", "deepseek"),
    "v5_4_qwen30b": ("mctsv8_vpw_v5_4_qwen30b", lambda *a, **k: v54qwen_entry.mcts_forward_vpw_v5_2(*a, **k), "vpw_v5_4_qwen30b", "qwen30b"),
}
DATASETS = {
    "aime2026": ROOT / "data" / "AIME2026" / "aime2026.jsonl",
    "math500_level5": ROOT / "data" / "math500_level5.json",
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


def load_records_math500(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    records = []
    for r in rows:
        extra = r.get("extra_info") or {}
        records.append({"id": r["id"], "problem": r["problem"], "gold": str(extra["answer"]),
                        "subject": extra.get("subject"), "level": extra.get("level")})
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


# ---------------------------------------------------------------- rollout wrapper (observer only)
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
    model = getattr(self.root, "model", None)  # nodes carry the DeepSeek model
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
        types = getattr(node, "sub_question_types", None) or []
        visits = mcts.N.get(node, 0)
        nodes.append({
            "id": node_id, "parent": parent_id, "depth": node.depth, "status": status,
            "source": getattr(node, "generation_source", "normal"),
            "solver_type": types[-1] if types else None,
            "best_normal_score": num(getattr(node, "v51_best_normal_score", None)),
            "code_check": getattr(node, "code_check", None),
            "created_at_rollout": obs["created"].get(node),
            "visit_rollouts": obs["visits"].get(node, []),
            "question": node.sub_questions[-1] if node.sub_questions else None,
            "answer": node.sub_answers[-1] if node.sub_answers else None,
            "r0": num(getattr(node, "original_question_reward", None)),
            "r1": num(getattr(node, "original_answer_reward", None)),
            "prior": num(getattr(node, "activation_original_score", None)),
            "N": visits, "Q": num(mcts.Q.get(node)), "mean": num(mcts.Q.get(node, 0) / visits) if visits else None,
            "search_reward": num(node.reward),
            "is_terminal": bool(node.is_terminal), "expanded": node in mcts.children,
            "normal_gap": num(getattr(node, "v41_normal_gap", None)),
            "diversity_forced": bool(getattr(node, "v41_diversity_forced", False)),
            "forced_selection_count": getattr(node, "v41_forced_selection_count", 0),
            "children": [f"{node_id}.{i}" for i in range(len(visible))],
            "hidden_reserve": [f"{node_id}.r{i}" for i in range(len(hidden))],
        })
        for i, child in enumerate(visible):
            source = getattr(child, "generation_source", "normal")
            walk(child, f"{node_id}.{i}", node_id,
                 "normal" if source == "normal" else "code_answer" if source == "code" else "reserve_opened")
        for i, child in enumerate(hidden):
            walk(child, f"{node_id}.r{i}", node_id, "reserve_hidden")

    walk(mcts.root, "0", None, "root")
    return {
        "rollouts": obs.get("idx", 0), "w_exp": mcts.w_exp, "aggr_reward": mcts.aggr_reward, "aggr_child": mcts.aggr_child,
        "rollout_usage": obs["usage"], "nodes": nodes, "final": final,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30, help="first N questions")
    p.add_argument("--ids", default=None, help="comma-separated question ids to run (overrides --n), e.g. 10,11,12")
    p.add_argument("--dataset", choices=sorted(DATASETS), default="aime2026")
    p.add_argument("--data", default=None, help="default: the dataset standard file")
    p.add_argument("--method", choices=sorted(METHODS), default="v5",
                   help="v5 = unmodified mctsv8_vpw_v5; v5_code = v5 + Python execution check of sub-answers")
    p.add_argument("--out", default=None, help="default: newoutputs/<dataset>_<method suffix>")
    p.add_argument("--rollouts", type=int, default=2)
    p.add_argument("--max-concurrency", type=int, default=16)
    p.add_argument("--max-rps", type=float, default=0)
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--question-workers", type=int, default=1)
    p.add_argument("--resume-rollouts", action="store_true",
                   help="extend finished questions: reload <id>mcts.pkl from --out/trees and run only the missing "
                        "rollouts up to --rollouts (e.g. r6 -> r10). Questions already in results.jsonl are re-run "
                        "(no extra cost if they already reached the target); results.jsonl is rewritten deduplicated "
                        "(old file kept as results.jsonl.bak). Questions without a pkl start from scratch.")
    p.add_argument("--use-system-proxy", action="store_true")
    p.add_argument("--reward-reason", choices=["on", "off"], default=None,
                   help="v5_2_qwen30b only: off = reward judge replies only 'Yes'/'No' (no reason); "
                        "default = value in the method yaml (reward_with_reason)")
    args = p.parse_args()
    global PROMPT_METHOD, _ENTRY
    PROMPT_METHOD, _ENTRY, default_out, llm_config = METHODS[args.method]
    if args.data is None:
        args.data = str(DATASETS[args.dataset])
    if args.out is None:
        suffix = default_out.split("_", 1)[1] if default_out.startswith("aime2026_") else default_out
        args.out = str(ROOT / "newoutputs" / (default_out if default_out.startswith("aime2026_") and args.dataset == "aime2026"
                                              else f"{args.dataset}_{suffix}"))
    if not args.use_system_proxy:
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    out = Path(args.out)
    trees_dir = out / "trees"
    trees_dir.mkdir(parents=True, exist_ok=True)

    is_math = args.dataset == "math500_level5"
    records = load_records_math500(args.data) if is_math else load_records(args.data)
    if args.ids:
        wanted = {s.strip() for s in args.ids.split(",") if s.strip()}
        records = [r for r in records if str(r["id"]) in wanted]
    else:
        records = records[: args.n]
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / f"{llm_config}.yaml")
    llm_cfg.max_concurrency = args.max_concurrency
    llm_cfg.max_rps = args.max_rps
    llm_cfg.max_workers = max(llm_cfg.max_workers, args.max_concurrency)
    llm_cfg.timeout = args.timeout
    llm_cfg.retries = args.retries
    pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / f"{PROMPT_METHOD}.yaml")
    pm_cfg.mcts_rollouts = args.rollouts
    if args.reward_reason is not None:
        if args.method not in ("v5_2_qwen30b", "v5_2_1_qwen30b", "v5_3_qwen30b", "v5_4_qwen30b"):
            raise SystemExit("--reward-reason is only supported with --method v5_2_qwen30b, v5_2_1_qwen30b, v5_3_qwen30b or v5_4_qwen30b")
        pm_cfg.reward_with_reason = args.reward_reason == "on"
    if pm_cfg.prune_low_reward_nodes:
        raise SystemExit("prune_low_reward_nodes must be False")
    cfg = OmegaConf.create({"llm": llm_cfg, "prompt_method": pm_cfg, "reward_method": "self_consistency"})
    # Select model class based on llm_config
    if llm_config == "qwen30b":
        model = Qwen30B_Model(cfg.llm, cfg)
    else:
        model = DeepSeek_Model(cfg.llm, cfg)

    (out / "config.json").write_text(json.dumps({
        "method": PROMPT_METHOD, "dataset": args.dataset, "data_file": args.data, "n_questions": len(records),
        "model_id": model.model_id, "llm": OmegaConf.to_container(llm_cfg),
        "prompt_method": OmegaConf.to_container(pm_cfg), "question_workers": args.question_workers,
        "source": "prompt_methods/mctsv8_vpw_v5 copied unmodified from cyan3906/SeEv-MCTS@dev; "
                  "prompt_methods/mctsv8_vpw_v3/mcts.py (StandardUCTVPWMCTS) from the same branch",
        "runner_patches": ["urllib direct connection (system proxy bypassed)" if not args.use_system_proxy else "system proxy",
                           "observer wrapper on AdaptiveGapVPWMCTS.rollout (records created/visited nodes + usage; no behaviour change)"],
        "grading": ("correct = union(latex_equiv_approx, metamath is_equiv) per MATH500_EVALUATION_METHODS.md; "
                    "latex_equiv_approx is an approximation of rStar latex_answer_check (scripts/math500_grade.py)"
                    if is_math else "correct = last integer in voted answer == gold integer"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    results_path = out / "results.jsonl"
    done = {}
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    done[str(row["id"])] = row
    prior = {}
    if args.resume_rollouts:
        # extend mode: finished questions are re-entered (their pkl is resumed), not skipped
        prior = dict(done)
        wanted_ids = {str(r["id"]) for r in records}
        done = {k: v for k, v in done.items() if k not in wanted_ids}
    todo = [r for r in records if str(r["id"]) not in done]
    print(f"{PROMPT_METHOD} on {args.dataset}: {len(records)} questions, {len(done)} done, {len(todo)} to run")
    print(f"model={model.model_id} rollouts={pm_cfg.mcts_rollouts} depth={pm_cfg.decompose_question_num} "
          f"tree_width={pm_cfg.tree_width} question_workers={args.question_workers}", flush=True)

    t_all = time.time()
    rows = list(done.values())

    def run_one(record):
        qid = str(record["id"])
        tree_path = trees_dir / f"{qid}.pkl"
        prev = prior.get(qid)
        before, t0 = model.usage_snapshot(), time.time()
        row = {"id": record["id"], "question": record["problem"], "gold": record["gold"]}
        try:
            res = _solve(record, tree_path, model, cfg, resume=args.resume_rollouts)
            mcts, root = res["mcts"], res["root"]
            row["rollouts_done"] = getattr(mcts, "trace_rollout_count", None)
            terminals = mcts.max_vote_terminal(root)
            final = {
                "response": res["response"], "raw_response": res["raw_response"],
                "answer_extract_status": res["answer_extract_status"],
                "valid_vote_count": res["memory"]["max_vote_terminal"]["valid_vote_count"],
                "excluded_vote_count": res["memory"]["max_vote_terminal"]["excluded_vote_count"],
                "answer_extractions": res["memory"]["max_vote_terminal"]["answer_extractions"],
                "vote_terminals": [
                    {"node": _node_path_id(mcts, n), "value": num(v), "answer": n.sub_answers[-1]} for n, v in terminals],
            }
            tree = export_tree(mcts, final)
            (trees_dir / f"{qid}.tree.json").write_text(json.dumps(tree, ensure_ascii=False), encoding="utf-8")
            for path, obj in ((tree_path, root), (trees_dir / f"{qid}mcts.pkl", mcts)):
                try:
                    with open(path, "wb") as handle:
                        pickle.dump(obj, handle)
                except Exception as exc:  # pickles are only for resume; never fail the question for them
                    print(f"[warn] pickle {path.name}: {type(exc).__name__}: {exc}", flush=True)
            row.update({
                "pred": res["response"], "raw_response": res["raw_response"],
                "answer_extract_status": res["answer_extract_status"],
                "valid_votes": final["valid_vote_count"], "excluded_votes": final["excluded_vote_count"],
                "terminal_answers": res["memory"]["max_vote_terminal"]["sub_answers"], "error": None,
            })
        except Exception as exc:
            row.update({"pred": None, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1500:]})
        usage = usage_delta(model.usage_snapshot(), before)
        gen, rew = usage.get("by_kind", {}).get("generation", {}), usage.get("by_kind", {}).get("reward", {})
        row.update({
            "seconds": round(time.time() - t0, 1), "requests": usage.get("requests"),
            "failed_requests": usage.get("failed"), "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": gen.get("completion_tokens"),  # generation only
            "generation_prompt_tokens": gen.get("prompt_tokens"), "reward_prompt_tokens": rew.get("prompt_tokens"),
            "reward_completion_tokens": rew.get("completion_tokens"),
            "generation_requests": gen.get("requests"), "reward_requests": rew.get("requests"),
        })
        if prev and not row.get("error"):
            # extend mode: report cumulative cost (earlier run + this run) so summary totals stay correct
            row["seconds_this_run"] = row["seconds"]
            for key in ("seconds", "requests", "failed_requests", "prompt_tokens", "completion_tokens",
                        "generation_prompt_tokens", "reward_prompt_tokens", "reward_completion_tokens",
                        "generation_requests", "reward_requests"):
                if isinstance(prev.get(key), (int, float)) and isinstance(row.get(key), (int, float)):
                    row[key] = round(row[key] + prev[key], 1) if key == "seconds" else row[key] + prev[key]
        if is_math:
            g = math500_grade.grade(row.get("pred") if not row.get("error") else "", record["gold"])
            row.update({k: g[k] for k in ("latex_correct", "metamath_correct", "union_correct", "failed",
                                          "latex_grader_error", "metamath_grader_error")})
            row.update({"subject": record.get("subject"), "level": record.get("level")})
            row["correct"] = bool(g["union_correct"]) and not row.get("error")
        else:
            row["correct"] = (not row.get("error")) and last_int(row.get("pred")) == int(record["gold"])
        with open(results_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = "ERR" if row.get("error") else ("OK " if row["correct"] else "BAD")
        print(f"[{mark}] id={row['id']} pred={row.get('pred')!r} gold={row['gold']!r} req={row['requests']} "
              f"fail={row['failed_requests']} {row['seconds']}s {row.get('error') or ''}", flush=True)
        if row.get("error") and prev:
            return prev  # extend mode: a failed extension must not replace the earlier successful row
        return row

    with ThreadPoolExecutor(max(1, args.question_workers)) as pool:
        rows += list(pool.map(run_one, todo))

    rows.sort(key=lambda r: int(r["id"]) if str(r["id"]).isdigit() else str(r["id"]))
    if args.resume_rollouts:
        import shutil
        shutil.copy2(results_path, results_path.with_name(results_path.name + ".bak"))
        results_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    errors = [r for r in rows if r.get("error")]
    correct = sum(bool(r.get("correct")) for r in rows)
    summary = {
        "method": PROMPT_METHOD, "dataset": args.dataset, "rollouts": pm_cfg.mcts_rollouts, "questions": len(rows),
        "errors": len(errors), "correct": correct, "accuracy": correct / len(rows) if rows else None,
        "wall_seconds_this_run": round(time.time() - t_all, 1),
        "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in rows),
        "completion_tokens": sum(r.get("completion_tokens") or 0 for r in rows),
        "reward_prompt_tokens": sum(r.get("reward_prompt_tokens") or 0 for r in rows),
        "reward_completion_tokens": sum(r.get("reward_completion_tokens") or 0 for r in rows),
        "requests": sum(r.get("requests") or 0 for r in rows),
        "failed_requests": sum(r.get("failed_requests") or 0 for r in rows),
        "process_stats": {k: model.stats[k] for k in ("requests", "failed", "retries", "prompt_tokens", "unparsed_rewards")},
        "process_by_kind": model.stats["by_kind"], "rate_limiter": model.limiter.snapshot(),
    }
    if is_math and rows:
        for key in ("latex_correct", "metamath_correct", "union_correct"):
            c = sum(bool(r.get(key)) for r in rows)
            summary[key] = {"correct": c, "accuracy": c / len(rows)}
        summary["grader_disagreements"] = sum(bool(r.get("latex_correct")) != bool(r.get("metamath_correct")) for r in rows)
        summary["note"] = "latex_correct is an approximation of rStar latex_answer_check, not the original checker"
        _write_math_artifacts(out, rows, args.data)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _write_math_artifacts(out, rows, data_path):
    """Standard MATH500 artifacts (MATH500_EVALUATION_METHODS.md section 10); latex = approximate checker."""
    import csv
    import statistics as st

    n = len(rows)
    for fname, key in (("evaluation_latex_answer_check.json", "latex_correct"),
                       ("evaluation_metamath_is_equiv.json", "metamath_correct"),
                       ("evaluation_union.json", "union_correct")):
        c = sum(bool(r.get(key)) for r in rows)
        (out / fname).write_text(json.dumps({"method": key, "total_items": n, "correct": c, "accuracy": c / n,
                                             "approximate": key == "latex_correct"}, indent=2), encoding="utf-8")
    ts = sorted(r["seconds"] for r in rows if isinstance(r.get("seconds"), (int, float)))
    if ts:
        q = lambda frac: ts[min(len(ts) - 1, int(round(frac * (len(ts) - 1))))]
        (out / "evaluation_time.json").write_text(json.dumps({
            "count": len(ts), "total_seconds": sum(ts), "total_hours": sum(ts) / 3600, "mean_seconds": st.mean(ts),
            "median_seconds": st.median(ts), "p75_seconds": q(.75), "p90_seconds": q(.9), "p95_seconds": q(.95),
            "min_seconds": ts[0], "max_seconds": ts[-1], "questions_per_hour": 3600 / st.mean(ts)}, indent=2), encoding="utf-8")
    fields = ["item_id", "subject", "level", "prediction", "target", "latex_correct", "metamath_correct", "union_correct",
              "answer_extract_status", "failed", "time_seconds", "latex_grader_error", "metamath_grader_error"]
    with open(out / "evaluation_items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for r in rows:
            w.writerow([r["id"], r.get("subject"), r.get("level"), r.get("pred"), r.get("gold"), r.get("latex_correct"),
                        r.get("metamath_correct"), r.get("union_correct"), r.get("answer_extract_status"), r.get("failed"),
                        r.get("seconds"), r.get("latex_grader_error"), r.get("metamath_grader_error")])
    (out / "evaluation_manifest.json").write_text(json.dumps({
        "input_results": str(out / "results.jsonl"), "data_file": data_path, "total_items": n,
        "graders": {"latex_answer_check": "APPROXIMATION (scripts/math500_grade.py), not the rStar original",
                    "metamath_is_equiv": "re-implementation of rStar metamath_utils.is_equiv"},
        "grader_disagreement_count": sum(bool(r.get("latex_correct")) != bool(r.get("metamath_correct")) for r in rows),
        "files": ["evaluation_latex_answer_check.json", "evaluation_metamath_is_equiv.json", "evaluation_union.json",
                  "evaluation_time.json", "evaluation_items.csv"]}, indent=2), encoding="utf-8")


def _node_path_id(mcts, node):
    ids, cur = [], node
    # positional id: walk up via parent links
    chain = []
    while cur is not None:
        chain.append(cur)
        cur = getattr(cur, "parent", None)
    chain.reverse()
    out = "0"
    for parent, child in zip(chain, chain[1:]):
        siblings = list(mcts.children.get(parent, []))
        out += f".{siblings.index(child)}" if child in siblings else ".?"
    return out


def _solve(record, tree_path, model, cfg, resume=False):
    # resume: continue from <id>mcts.pkl (written next to <id>.pkl) when it exists, else start a fresh tree
    is_pkl = bool(resume) and (tree_path.parent / f"{tree_path.stem}mcts.pkl").exists()
    return _ENTRY(record["problem"], None, is_pkl, str(tree_path), model, cfg, embedding_model=None)


if __name__ == "__main__":
    main()
