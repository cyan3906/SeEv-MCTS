from prompt_methods.mctsv8_vpw.chartqa_mcts import VPWReasoningNode
from prompt_methods.mctsv8.utils_call import select_deduplicated_indices

from .generation import (
    generate_diverse_candidates,
    generate_normal_candidates,
    score_candidates_batch_v5,
)
from .policy import get_stage_policy


class AdaptiveVPWReasoningNode(VPWReasoningNode):
    def __init__(self, *args, sub_question_types=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.sub_question_types = list(sub_question_types or [])
        self.generation_mode = (
            "forced_final" if self.generation_source == "forced_final"
            else "diversity" if str(self.generation_source).startswith("divgen")
            else "normal"
        )

    def _child_node(
        self,
        question,
        sub_questions,
        sub_answers,
        r0,
        r1,
        generation_source="normal",
    ):
        return AdaptiveVPWReasoningNode(
            question,
            sub_questions,
            sub_answers,
            self.depth + 1,
            parent=self,
            r0=r0,
            r1=r1,
            cfg=self.cfg,
            model=self.model,
            embedding_model=self.embedding_model,
            image_url=self.image_url,
            generation_source=generation_source,
        )

    def _build_child(self, candidate, reward, generation_source):
        question, answer, solver_type, *metadata = candidate
        child = self._child_node(
            self.question,
            self.sub_questions + [question],
            self.sub_answers + [answer],
            reward["sub_question_reward"],
            reward["sub_answer_reward"],
            generation_source=generation_source,
        )
        child.sub_question_types = self.sub_question_types + [solver_type]
        child.code_execution = metadata[0] if metadata else {
            "solver_type": solver_type,
            "code_assist_attempted": False,
            "code_execution": None,
        }
        return child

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
        if self.cfg.prompt_method.is_deduplicate:
            indices = select_deduplicated_indices(
                [candidate[0] for candidate in candidates],
                embedding_model=self.embedding_model,
                batch_size=getattr(
                    self.cfg.prompt_method,
                    "embedding_batch_size",
                    32,
                ),
                similarity_threshold=getattr(
                    self.cfg.prompt_method,
                    "embedding_similarity_threshold",
                    0.9,
                ),
            )
            candidates = [candidates[i] for i in indices]

        rewards = score_candidates_batch_v5(
            self.cfg,
            self.image_url,
            self.model,
            self.question,
            self.sub_questions,
            self.sub_answers,
            candidates=candidates,
        )
        normal_count = min(len(normal_candidates), len(candidates))
        self.children = [
            self._build_child(
                candidate,
                reward,
                "forced_final" if policy.stage == "terminal" else "normal",
            )
            for candidate, reward in zip(
                candidates[:normal_count],
                rewards[:normal_count],
            )
        ]
        self.reserve_pool = [
            self._build_child(candidate, reward, "divgen")
            for candidate, reward in zip(
                candidates[normal_count:],
                rewards[normal_count:],
            )
        ]
        self.reserve_pool.sort(key=lambda child: child.reward, reverse=True)
        self.reserve_generated_count = len(self.reserve_pool)
        return self.children

    def __getstate__(self):
        state = super().__getstate__()
        state["sub_question_types"] = list(self.sub_question_types)
        state["generation_mode"] = getattr(self, "generation_mode", "normal")
        state["code_execution"] = getattr(self, "code_execution", None)
        for name, default in (
            ("v41_previous_normal_gap", None),
            ("v41_normal_gap", None),
            ("v41_normal_score", None),
            ("v41_last_normal_gap", None),
            ("v41_gap_delta", None),
            ("v41_diversity_forced", False),
            ("v41_forced_selection_count", 0),
        ):
            state[name] = getattr(self, name, default)
        return state
