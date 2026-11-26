import os
import pickle

from tqdm import trange

from prompt_methods.mctsv8.chartqa_mcts import select_explicit_answer_vote
from prompt_methods.mctsv8_vpw.chartqa_mcts import VPWReasoningNode, _tree_audit

from .mcts import StandardUCTVPWMCTS


def mcts_forward_vpw_v3(
    query,
    img_path,
    is_pkl,
    tree_save_path,
    model,
    cfg=None,
    embedding_model=None,
):
    if is_pkl:
        mcts_path = os.path.join(
            os.path.dirname(tree_save_path),
            f"{os.path.basename(tree_save_path).split('.')[0]}mcts.pkl",
        )
        with open(mcts_path, "rb") as handle:
            mcts = pickle.load(handle)
        root = mcts.root
        if root is None:
            raise RuntimeError("VPW MCTS checkpoint is missing its canonical root")
    else:
        mcts = StandardUCTVPWMCTS(w_exp=1, aggr_reward="mean")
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
        if tree_save_path:
            trace_stem = os.path.splitext(tree_save_path)[0]
            mcts.configure_trace(
                f"{trace_stem}.trace.jsonl",
                f"{trace_stem}.trace.txt",
                reset=True,
            )
        for _ in trange(
            cfg.prompt_method.mcts_rollouts,
            desc="VPW v3 MCTS rollouts",
        ):
            mcts.rollout(root)

    terminal_nodes = mcts.max_vote_terminal(root)
    if not terminal_nodes:
        raise RuntimeError("VPW MCTS produced no terminal answer")

    final_answers = [node.sub_answers[-1] for node, _ in terminal_nodes]
    vote_result = select_explicit_answer_vote(final_answers)
    memory = {
        "max_vote_terminal": {
            "sub_questions": [
                node.sub_questions[-1] for node, _ in terminal_nodes
            ],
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
