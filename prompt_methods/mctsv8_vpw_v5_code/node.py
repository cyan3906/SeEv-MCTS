from prompt_methods.mctsv8_vpw_v5.node import AdaptiveVPWReasoningNode


class CodeCheckedVPWReasoningNode(AdaptiveVPWReasoningNode):
    """v5 node that also remembers the result of the Python check of its sub-answer (`code_check`)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.code_check = None

    def _child_node(self, question, sub_questions, sub_answers, r0, r1, generation_source="normal"):
        return CodeCheckedVPWReasoningNode(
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
        question, answer, solver_type, *rest = candidate
        if rest and rest[0] and rest[0].get("source") == "code":
            generation_source = "code"  # marked: answer comes from executed Python, not the model text
        child = self._child_node(
            self.question,
            self.sub_questions + [question],
            self.sub_answers + [answer],
            reward["sub_question_reward"],
            reward["sub_answer_reward"],
            generation_source=generation_source,
        )
        child.sub_question_types = self.sub_question_types + [solver_type]
        child.code_check = rest[0] if rest else None
        return child

    def __getstate__(self):
        state = super().__getstate__()
        state["code_check"] = getattr(self, "code_check", None)
        return state
