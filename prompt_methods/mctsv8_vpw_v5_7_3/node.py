"""v5.5 node: v5.2 search with v5.5 terminal candidate generation."""

from prompt_methods.mctsv8_vpw.policy import StagePolicy, compute_progress
from prompt_methods.mctsv8_vpw_v5_code.node import CodeCheckedVPWReasoningNode

from .conditions import conditions_for, with_conditions
from .generation import generate_diverse_candidates, generate_normal_candidates, score_candidates_batch_v5


def stage_policy_v55(depth, cfg):
    pm = cfg.prompt_method
    progress = compute_progress(depth, pm.decompose_question_num)
    if progress < getattr(pm, "shallow_progress_threshold", 0.375):
        return StagePolicy(progress, "shallow", int(pm.normal_tree_width), int(pm.reserve_tree_width))
    if progress < getattr(pm, "deep_progress_threshold", 0.75):
        return StagePolicy(progress, "middle", int(pm.normal_tree_width), 0)
    return StagePolicy(progress, "deep", int(pm.deep_tree_width), 0)


class V55ReasoningNode(CodeCheckedVPWReasoningNode):
    """v5.2 node behavior with v5.5's terminal generation hook."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.v51_best_normal_score = None
        self.v52_quality_gap = None

    def _child_node(self, question, sub_questions, sub_answers, r0, r1, generation_source="normal"):
        return V55ReasoningNode(
            question, sub_questions, sub_answers, self.depth + 1,
            parent=self, r0=r0, r1=r1, cfg=self.cfg, model=self.model,
            embedding_model=self.embedding_model, image_url=self.image_url,
            generation_source=generation_source,
        )

    def _get_children(self):
        self._visited = True
        if self.is_terminal:
            return self.children

        # v5.7.3: the geometry pipeline caches its results on this problem's root node. The root is
        # passed down explicitly: the model object is shared by every problem running in parallel,
        # so it must not carry per-problem state.
        root = self
        while root.parent is not None:
            root = root.parent

        # The prepared condition list goes into every prompt that carries the problem text: generation,
        # diverse candidates, scoring and Python solving. The nodes keep the original text.
        prompt_question = with_conditions(self.question, conditions_for(self.cfg, root))

        policy = stage_policy_v55(self.depth, self.cfg)
        self.progress = policy.progress
        self.search_stage = policy.stage
        normal_candidates = generate_normal_candidates(
            self.cfg, self.image_url, self.model, prompt_question, self.sub_questions, self.sub_answers,
            depth=self.depth, width=policy.normal_width, geom_root=root,
        )
        diverse_candidates = []
        if policy.reserve_width:
            diverse_candidates = generate_diverse_candidates(
                self.cfg, self.image_url, self.model, prompt_question, self.sub_questions, self.sub_answers,
                normal_candidates, depth=self.depth, count=policy.reserve_width,
            )[:policy.reserve_width]

        candidates = normal_candidates + diverse_candidates
        rewards = score_candidates_batch_v5(
            self.cfg, self.image_url, self.model, prompt_question, self.sub_questions, self.sub_answers,
            candidates=candidates,
        )
        normal_count = len(normal_candidates)
        self.children = [
            self._build_child(candidate, reward, "normal")
            for candidate, reward in zip(normal_candidates, rewards[:normal_count])
        ]
        self.reserve_pool = [
            self._build_child(candidate, reward, "divgen")
            for candidate, reward in zip(diverse_candidates, rewards[normal_count:])
        ]
        self.reserve_pool.sort(key=lambda child: child.reward, reverse=True)
        self.reserve_generated_count = len(self.reserve_pool)
        return self.children

    def __getstate__(self):
        state = super().__getstate__()
        state["v51_best_normal_score"] = getattr(self, "v51_best_normal_score", None)
        state["v52_quality_gap"] = getattr(self, "v52_quality_gap", None)
        state["v573_geometry"] = getattr(self, "v573_geometry", None)
        state["v573_conditions"] = getattr(self, "v573_conditions", None)
        return state
