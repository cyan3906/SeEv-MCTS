import os
import pickle

from tqdm import trange

from prompt_methods.mctsv8.utils_call import select_explicit_answer_vote
from prompt_methods.mctsv8_vpw.chartqa_mcts import VPWReasoningNode
from prompt_methods.mctsv8_vpw.generation import (
    generate_diverse_candidates,
    generate_normal_candidates,
)
from prompt_methods.mctsv8_vpw.mcts import VPWMCTS
from prompt_methods.mctsv8_vpw.policy import get_stage_policy

from .generation import score_candidates_joint


class RescoringV2VPWReasoningNode(VPWReasoningNode):
    def __init__(
        self,
        question,
        sub_questions,
        sub_answers,
        depth,
        parent=None,
        r0=0.0,
        r1=0.0,
        relevance_reward=0.0,
        non_redundancy_reward=0.0,
        progress_reward=0.0,
        absolute_question_reward=0.0,
        relative_rank_score=0.5,
        base_sub_answer_reward=None,
        p3pro_applied=False,
        cfg=None,
        model=None,
        embedding_model=None,
        image_url=None,
        generation_source="normal",
    ):
        super().__init__(
            question,
            sub_questions,
            sub_answers,
            depth,
            parent=parent,
            r0=r0,
            r1=r1,
            cfg=cfg,
            model=model,
            embedding_model=embedding_model,
            image_url=image_url,
            generation_source=generation_source,
        )
        self.relevance_reward = relevance_reward
        self.non_redundancy_reward = non_redundancy_reward
        self.progress_reward = progress_reward
        self.absolute_question_reward = absolute_question_reward
        self.relative_rank_score = relative_rank_score
        self.sub_question_reward = r0
        self.sub_answer_reward = r1
        self.base_sub_answer_reward = (
            r1 if base_sub_answer_reward is None else base_sub_answer_reward
        )
        self.p3pro_applied = p3pro_applied

    def _child_node(
        self,
        question,
        sub_questions,
        sub_answers,
        r0,
        r1,
        generation_source="normal",
        relevance_reward=0.0,
        non_redundancy_reward=0.0,
        progress_reward=0.0,
        absolute_question_reward=0.0,
        relative_rank_score=0.5,
        base_sub_answer_reward=None,
        p3pro_applied=False,
    ):
        return RescoringV2VPWReasoningNode(
            question,
            sub_questions,
            sub_answers,
            self.depth + 1,
            parent=self,
            r0=r0,
            r1=r1,
            relevance_reward=relevance_reward,
            non_redundancy_reward=non_redundancy_reward,
            progress_reward=progress_reward,
            absolute_question_reward=absolute_question_reward,
            relative_rank_score=relative_rank_score,
            base_sub_answer_reward=base_sub_answer_reward,
            p3pro_applied=p3pro_applied,
            cfg=self.cfg,
            model=self.model,
            embedding_model=self.embedding_model,
            image_url=self.image_url,
            generation_source=generation_source,
        )

    def _build_child(self, candidate, reward, generation_source):
        sub_question, sub_answer = candidate
        return self._child_node(
            self.question,
            self.sub_questions + [sub_question],
            self.sub_answers + [sub_answer],
            reward["sub_question_reward"],
            reward["sub_answer_reward"],
            generation_source=generation_source,
            relevance_reward=reward["relevance_reward"],
            non_redundancy_reward=reward["non_redundancy_reward"],
            progress_reward=reward["progress_reward"],
            absolute_question_reward=reward["absolute_question_reward"],
            relative_rank_score=reward["relative_rank_score"],
            base_sub_answer_reward=reward["base_sub_answer_reward"],
            p3pro_applied=reward["p3pro_applied"],
        )

    def _get_children(self):
        self._visited = True
        if self.is_terminal:
            return self.children

        policy = get_stage_policy(
            self.depth,
            self.cfg.prompt_method.decompose_question_num,
        )
        self.progress = policy.progress
        self.search_stage = policy.stage
        normal_candidates = generate_normal_candidates(
            self.cfg,
            self.image_url,
            self.model,
            self.question,
            self.sub_questions,
            self.sub_answers,
            depth=self.depth,
            width=policy.normal_width,
        )
        diverse_candidates = []
        if policy.reserve_width:
            diverse_candidates = generate_diverse_candidates(
                self.cfg,
                self.image_url,
                self.model,
                self.question,
                self.sub_questions,
                self.sub_answers,
                normal_candidates,
                depth=self.depth,
            )[: policy.reserve_width]

        candidates = normal_candidates + diverse_candidates
        rewards = score_candidates_joint(
            self.cfg,
            self.image_url,
            self.model,
            self.question,
            self.sub_questions,
            self.sub_answers,
            candidates=candidates,
        )
        normal_count = len(normal_candidates)
        self.children = [
            self._build_child(candidate, reward, "normal")
            for candidate, reward in zip(
                normal_candidates, rewards[:normal_count]
            )
        ]
        self.reserve_pool = [
            self._build_child(candidate, reward, "divgen")
            for candidate, reward in zip(
                diverse_candidates, rewards[normal_count:]
            )
        ]
        self.reserve_pool.sort(key=lambda child: child.reward, reverse=True)
        self.reserve_generated_count = len(self.reserve_pool)
        return self.children

    def __getstate__(self):
        state = super().__getstate__()
        state.update(
            {
                "relevance_reward": self.relevance_reward,
                "non_redundancy_reward": self.non_redundancy_reward,
                "progress_reward": self.progress_reward,
                "absolute_question_reward": self.absolute_question_reward,
                "relative_rank_score": self.relative_rank_score,
                "sub_question_reward": self.sub_question_reward,
                "sub_answer_reward": self.sub_answer_reward,
                "base_sub_answer_reward": self.base_sub_answer_reward,
                "p3pro_applied": self.p3pro_applied,
            }
        )
        return state


def _tree_audit(root, mcts):
    audit = []
    stack = [root]
    seen = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        audit.append(
            {
                "depth": node.depth,
                "progress": getattr(node, "progress", None),
                "search_stage": getattr(node, "search_stage", None),
                "generation_source": getattr(
                    node, "generation_source", "normal"
                ),
                "activation_original_score": getattr(
                    node, "activation_original_score", None
                ),
                "original_question_reward": getattr(
                    node, "original_question_reward", None
                ),
                "original_answer_reward": getattr(
                    node, "original_answer_reward", None
                ),
                "relevance_reward": getattr(node, "relevance_reward", None),
                "non_redundancy_reward": getattr(
                    node, "non_redundancy_reward", None
                ),
                "progress_reward": getattr(node, "progress_reward", None),
                "absolute_question_reward": getattr(
                    node, "absolute_question_reward", None
                ),
                "relative_rank_score": getattr(
                    node, "relative_rank_score", None
                ),
                "sub_question_reward": getattr(
                    node, "sub_question_reward", None
                ),
                "sub_answer_reward": getattr(node, "sub_answer_reward", None),
                "base_sub_answer_reward": getattr(
                    node, "base_sub_answer_reward", None
                ),
                "p3pro_applied": getattr(node, "p3pro_applied", False),
                "backprop_mean": getattr(node, "latest_backprop_mean", None),
                "activation_score": getattr(
                    node, "latest_activation_score", None
                ),
                "reserve_generated_count": getattr(
                    node, "reserve_generated_count", 0
                ),
                "reserve_opened_count": getattr(
                    node, "reserve_opened_count", 0
                ),
                "reserve_remaining_count": len(
                    getattr(node, "reserve_pool", [])
                ),
            }
        )
        stack.extend(getattr(node, "reserve_pool", []))
        stack.extend(getattr(node, "children", []))
        stack.extend(mcts.children.get(node, []))
    return audit


def mcts_forward_vpw_rescoring_v2(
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
            raise RuntimeError(
                "Rescoring V2 VPW MCTS checkpoint is missing its canonical root"
            )
        if not isinstance(root, RescoringV2VPWReasoningNode):
            raise TypeError(
                "Rescoring V2 VPW checkpoint root must be a "
                "RescoringV2VPWReasoningNode"
            )
    else:
        mcts = VPWMCTS(w_exp=1, aggr_reward="mean", aggr_child="max")
        root = RescoringV2VPWReasoningNode(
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
        for _ in trange(
            cfg.prompt_method.mcts_rollouts,
            desc="Rescoring V2 VPW MCTS rollouts",
        ):
            mcts.rollout(root)

    terminal_nodes = mcts.max_vote_terminal(root)
    if not terminal_nodes:
        raise RuntimeError("Rescoring V2 VPW MCTS produced no terminal answer")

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

