from prompt_methods.mctsv8_vpw.chartqa_mcts import VPWReasoningNode


class AdaptiveVPWReasoningNode(VPWReasoningNode):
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

    def __getstate__(self):
        state = super().__getstate__()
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
