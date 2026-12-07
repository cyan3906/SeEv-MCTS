import os
import pickle

from tqdm import trange

from prompt_methods.mctsv8.chartqa_mcts import select_explicit_answer_vote
from prompt_methods.mctsv8.utils_call import default_call, generate_message
from prompt_methods.mctsv8_vpw import chartqa_mcts as _base
from .generation import (
    generate_diverse_candidates,
    generate_normal_candidates,
    score_candidates_batch_v5,
)

from .mcts import AdaptiveGapVPWMCTS
from .node import AdaptiveVPWReasoningNode


def _tree_audit_v41(root, mcts):
    audit, stack, seen = [], [root], set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        audit.append(
            {
                "depth": node.depth,
                "generation_source": getattr(node, "generation_source", "normal"),
                "normal_gap": getattr(node, "v41_normal_gap", None),
                "previous_normal_gap": getattr(node, "v41_previous_normal_gap", None),
                "gap_delta": getattr(node, "v41_gap_delta", None),
                "diversity_forced": getattr(node, "v41_diversity_forced", False),
                "forced_selection_count": getattr(node, "v41_forced_selection_count", 0),
                "reserve_generated_count": getattr(node, "reserve_generated_count", 0),
                "reserve_opened_count": getattr(node, "reserve_opened_count", 0),
                "reserve_remaining_count": len(getattr(node, "reserve_pool", [])),
            }
        )
        stack.extend(mcts.children.get(node, []))
    return audit


def _terminal_fallback(query, root, mcts, model, cfg, image_url):
    """Turn the deepest searched leaf into a final-answer node when needed."""
    leaves = []
    stack = [root]
    while stack:
        node = stack.pop()
        children = mcts.children.get(node, [])
        if not children:
            leaves.append(node)
        else:
            stack.extend(children)
    if not leaves:
        return []
    leaf = max(leaves, key=lambda node: (getattr(node, "depth", 0), getattr(node, "reward", 0.0)))
    history = "\n".join(
        f"Step {i}: {q}\nAnswer: {a}"
        for i, (q, a) in enumerate(zip(leaf.sub_questions, leaf.sub_answers), 1)
    )
    prompt = (
        "The search reached a leaf before producing a final marker. Solve the original "
        "problem now using the verified history. Return the final answer and reasoning; "
        "do not generate another sub-question.\n\nOriginal problem:\n"
        f"{query}\n\nVerified history:\n{history}"
    )
    messages = generate_message(cfg, prompt, image_url, text_only=True, step=0)
    if not messages:
        return []
    responses = default_call(cfg, messages, model, [], "terminal fallback", n=1)
    if not responses or not responses[0].strip():
        return []
    terminal_q = f"Now we can answer the question: {query}"
    terminal = leaf._child_node(
        leaf.question,
        leaf.sub_questions + [terminal_q],
        leaf.sub_answers + [responses[0].strip()],
        0.0,
        0.0,
        generation_source="terminal_fallback",
    )
    terminal.code_execution = {
        "solver_type": "fallback",
        "code_assist_attempted": False,
        "code_execution": None,
    }
    mcts.children.setdefault(leaf, []).append(terminal)
    return [(terminal, 0.0)]


def mcts_forward_vpw_v5_1(
    query, img_path, is_pkl, tree_save_path, model, cfg=None, embedding_model=None
):
    old_generator = _base.generate_diverse_candidates
    old_normal = _base.generate_normal_candidates
    old_score = _base.score_candidates_batch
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
                raise RuntimeError("VPW v4.1 checkpoint is missing its canonical root")
        else:
            mcts = AdaptiveGapVPWMCTS(w_exp=1, aggr_reward="mean")
            root = AdaptiveVPWReasoningNode(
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
            for _ in trange(cfg.prompt_method.mcts_rollouts, desc="VPW v4.1 MCTS rollouts"):
                mcts.rollout(root)

        terminal_nodes = mcts.max_vote_terminal(root)
        if not terminal_nodes and not is_pkl:
            terminal_nodes = _terminal_fallback(query, root, mcts, model, cfg, img_path)
        if not terminal_nodes:
            raise RuntimeError("VPW v5.1 MCTS produced no terminal answer")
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
        _base.generate_diverse_candidates = old_generator
        _base.generate_normal_candidates = old_normal
        _base.score_candidates_batch = old_score
