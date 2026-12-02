"""Entry point for v5 + Python execution check. Same search as mctsv8_vpw_v5 (AdaptiveGapVPWMCTS); only the
candidate generators are wrapped (generation.py) and nodes keep a `code_check` record (node.py)."""
import os
import pickle

from tqdm import trange

from prompt_methods.mctsv8.chartqa_mcts import select_explicit_answer_vote
from prompt_methods.mctsv8_vpw import chartqa_mcts as _base
from prompt_methods.mctsv8_vpw_v5.chartqa_mcts import _tree_audit_v41
from prompt_methods.mctsv8_vpw_v5.mcts import AdaptiveGapVPWMCTS

from .generation import generate_diverse_candidates, generate_normal_candidates, score_candidates_batch_v5
from .node import CodeCheckedVPWReasoningNode


def mcts_forward_vpw_v5_code(
    query, img_path, is_pkl, tree_save_path, model, cfg=None, embedding_model=None
):
    old = (_base.generate_diverse_candidates, _base.generate_normal_candidates, _base.score_candidates_batch)
    _base.generate_diverse_candidates = generate_diverse_candidates
    _base.generate_normal_candidates = generate_normal_candidates
    _base.score_candidates_batch = score_candidates_batch_v5
    try:
        if is_pkl:
            mcts_path = os.path.join(
                os.path.dirname(tree_save_path),
                f"{os.path.basename(tree_save_path).split('.')[0]}mcts.pkl",
            )
            with open(mcts_path, "rb") as handle:
                mcts = pickle.load(handle)
            root = mcts.root
            if root is None:
                raise RuntimeError("VPW v5+code checkpoint is missing its canonical root")
        else:
            mcts = AdaptiveGapVPWMCTS(w_exp=1, aggr_reward="mean")
            root = CodeCheckedVPWReasoningNode(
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
            for _ in trange(cfg.prompt_method.mcts_rollouts, desc="VPW v5+code MCTS rollouts"):
                mcts.rollout(root)

        terminal_nodes = mcts.max_vote_terminal(root)
        if not terminal_nodes:
            raise RuntimeError("VPW v5+code MCTS produced no terminal answer")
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
    finally:
        _base.generate_diverse_candidates, _base.generate_normal_candidates, _base.score_candidates_batch = old
