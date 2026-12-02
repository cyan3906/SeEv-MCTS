import json
import os
import pickle

from tqdm import trange

from prompt_methods.mctsv8.utils_call import select_explicit_answer_vote
from prompt_methods.mctsv8_vpw.chartqa_mcts import VPWReasoningNode, _tree_audit
from utils import token_usage

from .tracing import TracedVPWMCTS, atomic_json_write, export_tree


def _sidecar(tree_save_path, suffix):
    if not tree_save_path:
        return None
    return os.path.splitext(os.fspath(tree_save_path))[0] + suffix


def mcts_forward_vpw_v3(
    query,
    img_path,
    is_pkl,
    tree_save_path,
    model,
    cfg=None,
    embedding_model=None,
):
    """Same search as mctsv8_vpw, but UCT exploits the mean value Q/N.

    Visited node:   Q[n] / N[n] + w_exp * sqrt(ln N[parent] / N[n])
    Unvisited node: reward[n]   + w_exp * sqrt(ln N[parent])   (unchanged)

    Besides the usual pickles it writes, next to `tree_save_path`:
        <id>.trace.jsonl  one line per rollout (path, UCT tables, reserve events, expansions,
                          backprop, token cost); flushed after every rollout, so a crash keeps
                          the finished rollouts.
        <id>.tree.json    final tree with per-node created_at_rollout / visit_rollouts.
    """
    trace_file = _sidecar(tree_save_path, ".trace.jsonl")
    tree_file = _sidecar(tree_save_path, ".tree.json")

    if is_pkl:
        mcts_path = os.path.join(
            os.path.dirname(tree_save_path),
            f"{os.path.basename(tree_save_path).split('.')[0]}mcts.pkl",
        )
        with open(mcts_path, "rb") as handle:
            mcts = pickle.load(handle)
        root = mcts.root
        if root is None:
            raise RuntimeError("VPW v3 MCTS checkpoint is missing its canonical root")
    else:
        mcts = TracedVPWMCTS(w_exp=1, aggr_reward="mean", aggr_child="mean")
        root = VPWReasoningNode(
            question=query,
            sub_questions=[],
            sub_answers=[],
            depth=1,
            cfg=cfg,
            model=model,
            embedding_model=embedding_model,
            image_url=img_path,
        )
        mcts.root = root
        rollouts = cfg.prompt_method.mcts_rollouts
        trace = open(trace_file, "w", encoding="utf-8") if trace_file else None
        try:
            if trace:
                trace.write(
                    json.dumps(
                        {
                            "type": "meta",
                            "query": query,
                            "rollouts": rollouts,
                            "w_exp": mcts.w_exp,
                            "aggr_reward": mcts.aggr_reward,
                            "aggr_child": mcts.aggr_child,
                            "reserve_activation_threshold": getattr(
                                cfg.prompt_method, "reserve_activation_threshold", 0.8
                            ),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                trace.flush()
            for _ in trange(rollouts, desc="VPW v3 MCTS rollouts"):
                usage_before = token_usage.snapshot(model)
                record = mcts.rollout(root)
                record["type"] = "rollout"
                record["usage"] = token_usage.delta(token_usage.snapshot(model), usage_before)
                if trace:
                    trace.write(json.dumps(record, ensure_ascii=False) + "\n")
                    trace.flush()
        finally:
            if trace:
                trace.close()
        if tree_file:
            atomic_json_write(export_tree(root, mcts), tree_file)

    terminal_nodes = mcts.max_vote_terminal(root)
    if not terminal_nodes:
        raise RuntimeError("VPW v3 MCTS produced no terminal answer")

    final_answers = [node.sub_answers[-1] for node, _ in terminal_nodes]
    vote_result = select_explicit_answer_vote(final_answers)
    memory = {
        "max_vote_terminal": {
            "sub_questions": [node.sub_questions[-1] for node, _ in terminal_nodes],
            "sub_answers": final_answers,
            "answer_extractions": vote_result["candidates"],
            "valid_vote_count": vote_result["valid_vote_count"],
            "excluded_vote_count": vote_result["excluded_vote_count"],
            "excluded_candidate_indices": vote_result[
                "excluded_candidate_indices"
            ],
        },
        "vpw_tree_audit": _tree_audit(root, mcts),
    }
    return {
        "memory": memory,
        "response": vote_result["response"],
        "raw_response": vote_result["raw_response"],
        "answer_extract_status": vote_result["answer_extract_status"],
        "root": root,
        "mcts": mcts,
    }
