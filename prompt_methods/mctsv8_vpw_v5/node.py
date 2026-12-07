from prompt_methods.mctsv8_vpw.chartqa_mcts import VPWReasoningNode


class AdaptiveVPWReasoningNode(VPWReasoningNode):
    def __init__(self, *args, sub_question_types=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.sub_question_types = list(sub_question_types or [])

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

    def __getstate__(self):
        state = super().__getstate__()
        state["sub_question_types"] = list(self.sub_question_types)
        state["code_execution"] = getattr(self, "code_execution", None)
        for name, default in (
            ("v41_previous_normal_gap", None),
            ("v41_normal_gap", None),
            ("v41_last_normal_gap", None),
            ("v41_gap_delta", None),
            ("v41_diversity_forced", False),
            ("v41_forced_selection_count", 0),
        ):
            state[name] = getattr(self, name, default)
        return state
