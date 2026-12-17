"""Entry point for VPW v5.4 (Progressive Diversity Expansion - Bug Fixed).

v5.4 enhances v5.3 with:
- BUG FIX: Properly handles dict-format rewards
- Dynamic reserve generation when forced_selection_count >= 1
- Avoids N=0 waste by starting with 2+1 and expanding on demand
- Inherits v5.2's quality-weighted UCT and quality-driven diversity
"""
import os
import pickle

from tqdm import trange

from prompt_methods.mctsv8.chartqa_mcts import select_explicit_answer_vote
from prompt_methods.mctsv8_vpw_v5.chartqa_mcts import _tree_audit_v41

from .mcts import QualityGuidedV54MCTS
from .node import V52ReasoningNode


def mcts_forward_vpw_v5_2(
    query, img_path, is_pkl, tree_save_path, model, cfg=None, embedding_model=None
):
    """VPW v5.3 MCTS forward pass with progressive diversity expansion."""
    if is_pkl:
        mcts_path = os.path.join(
            os.path.dirname(tree_save_path),
            f"{os.path.basename(tree_save_path).split('.')[0]}mcts.pkl",
        )
        with open(mcts_path, "rb") as handle:
            mcts = pickle.load(handle)
        root = mcts.root
        if root is None:
            raise RuntimeError("VPW v5.2 checkpoint is missing its canonical root")

        # Resume: a loaded checkpoint must get its config params and cfg/model references back
        # before searching (same approach as v5.5).
        mcts._load_config_params(cfg)
        stack, seen = [root], set()
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            node.cfg = cfg
            node.model = model
            node.embedding_model = embedding_model
            stack.extend(getattr(node, "children", None) or [])
            stack.extend(getattr(node, "reserve_pool", None) or [])

        # Keep appending to the existing trace files instead of clearing them.
        if tree_save_path:
            stem = os.path.splitext(tree_save_path)[0]
            mcts.configure_trace(f"{stem}.trace.jsonl", f"{stem}.trace.txt", reset=False)

        # Only run the rollouts still missing to reach the target.
        already_completed = getattr(mcts, "trace_rollout_count", 0)
        target_rollouts = cfg.prompt_method.mcts_rollouts
        remaining_rollouts = max(0, target_rollouts - already_completed)
        print(
            f"[v5.2 Resume] Already completed: {already_completed} rollouts, target: {target_rollouts}, "
            f"executing: {remaining_rollouts} more",
            flush=True,
        )
        for _ in trange(remaining_rollouts, desc=f"VPW v5.2 MCTS rollouts ({already_completed} done)"):
            mcts.rollout(root)
    else:
        mcts = QualityGuidedV54MCTS(w_exp=1, aggr_reward="mean")

        # Load quality-guided config parameters
        mcts._load_config_params(cfg)

        root = V52ReasoningNode(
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
        if tree_save_path:
            stem = os.path.splitext(tree_save_path)[0]
            mcts.configure_trace(f"{stem}.trace.jsonl", f"{stem}.trace.txt", reset=True)
        for _ in trange(cfg.prompt_method.mcts_rollouts, desc="VPW v5.2 MCTS rollouts"):
            mcts.rollout(root)

    terminal_nodes = mcts.max_vote_terminal(root)
    if not terminal_nodes:
        raise RuntimeError("VPW v5.2 MCTS produced no terminal answer")
    final_answers = [node.sub_answers[-1] for node, _ in terminal_nodes]
    vote_result = select_explicit_answer_vote(final_answers)
    return {
        "memory": {
            "max_vote_terminal": {
                "sub_questions": [node.sub_questions[-1] for node, _ in terminal_nodes],
                "sub_answers": final_answers,
                "answer_extractions": vote_result["candidates"],
                "valid_vote_count": vote_result["valid_vote_count"],
                "excluded_vote_count": vote_result["excluded_vote_count"],
                "excluded_candidate_indices": vote_result["excluded_candidate_indices"],
            },
            "vpw_v5_tree_audit": _tree_audit_v41(root, mcts),
        },
        "response": vote_result["response"],
        "raw_response": vote_result["raw_response"],
        "answer_extract_status": vote_result["answer_extract_status"],
        "root": root,
        "mcts": mcts,
    }
