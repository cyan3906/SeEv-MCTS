"""Entry point for VPW v5.6.1."""

import os
import pickle

from tqdm import trange

from prompt_methods.mctsv8.chartqa_mcts import select_explicit_answer_vote
from prompt_methods.mctsv8_vpw_v5.chartqa_mcts import _tree_audit_v41

from .mcts import QualityGuidedV56MCTS
from .node import V55ReasoningNode


def mcts_forward_vpw_v5_6(query, img_path, is_pkl, tree_save_path, model, cfg=None, embedding_model=None):
    if is_pkl:
        mcts_path = os.path.join(
            os.path.dirname(tree_save_path),
            f"{os.path.basename(tree_save_path).split('.')[0]}mcts.pkl",
        )
        with open(mcts_path, "rb") as handle:
            mcts = pickle.load(handle)
        root = mcts.root
        if root is None:
            raise RuntimeError("VPW v5.6 checkpoint is missing its canonical root")

        # 🔥 恢复配置参数（pkl 加载后需要重新设置）
        mcts._load_config_params(cfg)

        # 🔥 恢复 root 节点的引用（pkl 序列化后可能丢失）
        root.cfg = cfg
        root.model = model
        root.embedding_model = embedding_model

        # 递归恢复所有子节点的引用
        def restore_node_refs(node):
            node.cfg = cfg
            node.model = model
            node.embedding_model = embedding_model
            for child in getattr(node, 'children', []):
                restore_node_refs(child)
            for child in getattr(node, 'reserve_pool', []):
                restore_node_refs(child)

        restore_node_refs(root)

        # 重新配置 trace（继续追加到已有文件）
        if tree_save_path:
            stem = os.path.splitext(tree_save_path)[0]
            mcts.configure_trace(f"{stem}.trace.jsonl", f"{stem}.trace.txt", reset=False)

        # 🔥 增量执行支持：只执行剩余的 rollout
        already_completed = getattr(mcts, 'trace_rollout_count', 0)
        target_rollouts = cfg.prompt_method.mcts_rollouts
        remaining_rollouts = max(0, target_rollouts - already_completed)

        if remaining_rollouts > 0:
            print(f"[v5.6 Resume] Already completed: {already_completed} rollouts, target: {target_rollouts}, executing: {remaining_rollouts} more")
            for _ in trange(remaining_rollouts, desc=f"VPW v5.6 MCTS rollouts ({already_completed} done)"):
                mcts.rollout(root)
        else:
            print(f"[v5.6 Resume] Already completed: {already_completed} rollouts, target: {target_rollouts}, no additional rollouts needed")
    else:
        mcts = QualityGuidedV56MCTS(w_exp=1, aggr_reward="mean")
        mcts._load_config_params(cfg)
        root = V55ReasoningNode(
            question=query, sub_questions=[], sub_answers=[], depth=1, cfg=cfg,
            model=model, embedding_model=embedding_model, image_url=img_path,
        )
        mcts.root = root
        if tree_save_path:
            stem = os.path.splitext(tree_save_path)[0]
            mcts.configure_trace(f"{stem}.trace.jsonl", f"{stem}.trace.txt", reset=True)
        for _ in trange(cfg.prompt_method.mcts_rollouts, desc="VPW v5.6 MCTS rollouts"):
            mcts.rollout(root)

    terminal_nodes = mcts.max_vote_terminal(root)
    if not terminal_nodes:
        raise RuntimeError("VPW v5.6 MCTS produced no terminal answer")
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
