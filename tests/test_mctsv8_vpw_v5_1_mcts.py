from types import SimpleNamespace

from prompt_methods.mctsv8_vpw_v5_1.mcts import AdaptiveGapVPWMCTS
from prompt_methods.mctsv8_vpw_v5_1.node import AdaptiveVPWReasoningNode


class Node:
    def __init__(self, reward, source="normal"):
        self._reward = reward
        self.generation_source = source
        self.children = []
        self.reserve_pool = []
        self.reserve_opened_count = 0
        self.cfg = SimpleNamespace(
            prompt_method=SimpleNamespace(
                diversity_gap_threshold=0.10,
                diversity_gap_improvement_threshold=0.02,
                reserve_activation_threshold=0.8,
            )
        )

    @property
    def reward(self):
        return self._reward


def test_v51_gap_trigger_forces_the_single_reserve_candidate():
    parent = Node(0.0)
    normal1 = Node(0.50)
    normal2 = Node(0.45)
    diversity = Node(0.80, "divgen")
    parent.children = [normal1, normal2]
    parent.reserve_pool = [diversity]

    mcts = AdaptiveGapVPWMCTS(w_exp=0)
    mcts.children[parent] = parent.children

    assert mcts.select_child(parent) is normal1
    assert mcts.select_child(parent) is diversity
    assert parent.v41_diversity_forced is True
    assert parent.reserve_opened_count == 1


def test_v51_node_preserves_solver_type_and_generation_source():
    node = AdaptiveVPWReasoningNode(
        "q",
        [],
        [],
        1,
        cfg=None,
        model=None,
        image_url=None,
    )
    child = node._child_node("q", ["sub"], ["answer"], 0.5, 0.5, "divgen")
    assert child.generation_source == "divgen"
    assert child.sub_question_types == []

def test_v51_node_expansion_uses_two_normal_and_one_reserve(monkeypatch):
    import prompt_methods.mctsv8_vpw_v5_1.node as node_module

    cfg = SimpleNamespace(
        prompt_method=SimpleNamespace(
            decompose_question_num=8,
            is_deduplicate=False,
            is_p3pro=False,
            is_p3=False,
        )
    )
    calls = {}

    def fake_normal(*args, depth, width):
        calls["normal_width"] = width
        return [
            ("normal-1", "answer-1", "A", {}),
            ("normal-2", "answer-2", "A", {}),
        ]

    def fake_diverse(*args, depth):
        calls["reserve_width"] = 1
        return [("diverse", "answer-diverse", "C", {})]

    def fake_score(*args, candidates):
        calls["candidate_count"] = len(candidates)
        return [
            {"sub_question_reward": 0.5, "sub_answer_reward": 0.5}
            for _ in candidates
        ]

    monkeypatch.setattr(node_module, "generate_normal_candidates", fake_normal)
    monkeypatch.setattr(node_module, "generate_diverse_candidates", fake_diverse)
    monkeypatch.setattr(node_module, "score_candidates_batch_v5", fake_score)

    node = node_module.AdaptiveVPWReasoningNode(
        "question",
        [],
        [],
        1,
        cfg=cfg,
        model=object(),
        image_url=None,
    )
    children = node._get_children()

    assert calls == {
        "normal_width": 2,
        "reserve_width": 1,
        "candidate_count": 3,
    }
    assert len(children) == 2
    assert len(node.reserve_pool) == 1
