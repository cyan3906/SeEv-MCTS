import math
import pickle
from types import SimpleNamespace

import pytest

import prompt_methods.mctsv8_vpw_rescoring.chartqa_mcts as rescoring_chart
from prompt_methods.mctsv8_vpw_rescoring.chartqa_mcts import (
    RescoringVPWReasoningNode,
    mcts_forward_vpw_rescoring,
)
from prompt_methods.mctsv8_vpw.chartqa_mcts import VPWReasoningNode
from prompt_methods.mctsv8_vpw.mcts import VPWMCTS


def make_cfg():
    return SimpleNamespace(
        llm=SimpleNamespace(name="Qwen2.5-VL-7B-Instruct", text_only=False),
        prompt_method=SimpleNamespace(
            attempt_num=3,
            decompose_question_num=8,
            tree_width=5,
            return_num=10,
            reward_prompt_batch_size=32,
            reserve_activation_threshold=0.8,
            mcts_rollouts=0,
        ),
    )


def make_node(**overrides):
    kwargs = dict(
        question="main problem",
        sub_questions=["candidate question"],
        sub_answers=["candidate answer"],
        depth=2,
        parent=object(),
        r0=0.7,
        r1=0.6,
        relevance_reward=0.8,
        non_redundancy_reward=0.5,
        progress_reward=0.7,
        base_sub_answer_reward=0.6,
        p3pro_applied=False,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )
    kwargs.update(overrides)
    return RescoringVPWReasoningNode(**kwargs)


def test_rescoring_node_keeps_dimension_scores():
    node = make_node()

    assert node.relevance_reward == 0.8
    assert node.non_redundancy_reward == 0.5
    assert node.progress_reward == 0.7
    assert node.sub_question_reward == 0.7
    assert node.sub_answer_reward == 0.6
    assert node.base_sub_answer_reward == 0.6
    assert node.p3pro_applied is False


def test_search_reward_uses_combined_question_and_answer_scores():
    node = make_node()

    assert node.reward == pytest.approx(math.sqrt(0.7 * 0.6))
    assert node._search_reward == pytest.approx(math.sqrt(0.7 * 0.6))


def test_terminal_node_keeps_forced_one_scores():
    root = RescoringVPWReasoningNode(
        question="main problem",
        sub_questions=[],
        sub_answers=[],
        depth=1,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )
    reward = {
        "relevance_reward": 1.0,
        "non_redundancy_reward": 1.0,
        "progress_reward": 1.0,
        "sub_question_reward": 1.0,
        "sub_answer_reward": 0.3,
        "base_sub_answer_reward": 0.3,
        "p3pro_applied": False,
    }

    terminal = root._build_child(
        ("Now we can answer the question: final?", "The answer is A"),
        reward,
        "normal",
    )

    assert terminal.is_terminal
    assert terminal.relevance_reward == 1.0
    assert terminal.non_redundancy_reward == 1.0
    assert terminal.progress_reward == 1.0
    assert terminal.sub_question_reward == 1.0
    assert terminal.sub_answer_reward == 0.3


def test_expansion_uses_rescoring_and_keeps_dimension_scores(monkeypatch):
    score_sizes = []
    monkeypatch.setattr(
        rescoring_chart,
        "generate_normal_candidates",
        lambda *args, width, **kwargs: [
            (f"normal question {index}", f"normal answer {index}")
            for index in range(width)
        ],
    )
    monkeypatch.setattr(
        rescoring_chart,
        "generate_diverse_candidates",
        lambda *args, **kwargs: [
            (f"diverse question {index}", f"diverse answer {index}")
            for index in range(3)
        ],
    )

    def fake_score(*args, candidates, **kwargs):
        score_sizes.append(len(candidates))
        return [
            {
                "relevance_reward": 0.8,
                "non_redundancy_reward": 0.5,
                "progress_reward": 0.7,
                "sub_question_reward": 0.7,
                "sub_answer_reward": 0.6,
                "base_sub_answer_reward": 0.6,
                "p3pro_applied": False,
            }
            for _ in candidates
        ]

    monkeypatch.setattr(rescoring_chart, "score_candidates_batch", fake_score)
    root = RescoringVPWReasoningNode(
        question="main problem",
        sub_questions=[],
        sub_answers=[],
        depth=1,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )

    visible = root.find_children()

    assert score_sizes == [8]
    assert len(visible) == 5
    assert len(root.reserve_pool) == 3
    assert all(isinstance(child, RescoringVPWReasoningNode) for child in visible)
    assert all(child.relevance_reward == 0.8 for child in visible)
    assert all(child.progress_reward == 0.7 for child in root.reserve_pool)


def test_pickle_state_contains_all_dimension_scores():
    node = make_node()

    state = node.__getstate__()
    restored = pickle.loads(pickle.dumps(node))

    assert state["relevance_reward"] == 0.8
    assert state["non_redundancy_reward"] == 0.5
    assert state["progress_reward"] == 0.7
    assert state["sub_question_reward"] == 0.7
    assert state["sub_answer_reward"] == 0.6
    assert restored.relevance_reward == 0.8
    assert restored.non_redundancy_reward == 0.5
    assert restored.progress_reward == 0.7


def test_tree_audit_contains_dimension_scores_for_visible_and_reserve_nodes():
    root = RescoringVPWReasoningNode(
        question="main problem",
        sub_questions=[],
        sub_answers=[],
        depth=1,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )
    visible = make_node(parent=root, generation_source="normal")
    terminal_reserve = make_node(
        parent=root,
        sub_questions=["Now we can answer the question: final?"],
        sub_answers=["The answer is A"],
        r0=1.0,
        r1=0.3,
        relevance_reward=1.0,
        non_redundancy_reward=1.0,
        progress_reward=1.0,
        base_sub_answer_reward=0.3,
        generation_source="divgen",
    )
    root.children = [visible]
    root.reserve_pool = [terminal_reserve]
    mcts = VPWMCTS()
    mcts.root = root
    mcts.children[root] = root.children

    audit = rescoring_chart._tree_audit(root, mcts)

    assert len(audit) == 3
    rows_by_source = {
        (row["generation_source"], row["depth"]): row for row in audit
    }
    normal_row = rows_by_source[("normal", 2)]
    reserve_row = rows_by_source[("divgen", 2)]
    assert normal_row["relevance_reward"] == 0.8
    assert normal_row["non_redundancy_reward"] == 0.5
    assert normal_row["progress_reward"] == 0.7
    assert normal_row["sub_question_reward"] == 0.7
    assert normal_row["sub_answer_reward"] == 0.6
    assert reserve_row["relevance_reward"] == 1.0
    assert reserve_row["non_redundancy_reward"] == 1.0
    assert reserve_row["progress_reward"] == 1.0


def write_mcts_checkpoint(tmp_path, root):
    mcts = VPWMCTS()
    mcts.root = root
    mcts.children[root] = root.children
    mcts_path = tmp_path / "samplemcts.pkl"
    root_path = tmp_path / "sample.pkl"
    mcts_path.write_bytes(pickle.dumps(mcts))
    root_path.write_bytes(pickle.dumps(root))
    return root_path


def test_forward_returns_compatible_vote_structure(tmp_path):
    root = RescoringVPWReasoningNode(
        question="main problem",
        sub_questions=[],
        sub_answers=[],
        depth=1,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )
    terminal = RescoringVPWReasoningNode(
        question="main problem",
        sub_questions=["Now we can answer the question: final?"],
        sub_answers=["The answer is A"],
        depth=2,
        parent=root,
        r0=1.0,
        r1=0.8,
        relevance_reward=1.0,
        non_redundancy_reward=1.0,
        progress_reward=1.0,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )
    root.children = [terminal]
    root_path = write_mcts_checkpoint(tmp_path, root)

    result = mcts_forward_vpw_rescoring(
        "ignored",
        "/tmp/problem.png",
        True,
        str(root_path),
        model=None,
        cfg=None,
    )

    assert result["response"] == "A"
    assert result["answer_extract_status"] == "ok"
    assert "max_vote_terminal" in result["memory"]
    assert "vpw_tree_audit" in result["memory"]
    terminal_rows = [
        row
        for row in result["memory"]["vpw_tree_audit"]
        if row["depth"] == 2
    ]
    assert terminal_rows[0]["relevance_reward"] == 1.0


def test_resume_rejects_non_rescoring_root(tmp_path):
    legacy_root = VPWReasoningNode(
        question="main problem",
        sub_questions=[],
        sub_answers=[],
        depth=1,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )
    root_path = write_mcts_checkpoint(tmp_path, legacy_root)

    with pytest.raises(TypeError, match="RescoringVPWReasoningNode"):
        mcts_forward_vpw_rescoring(
            "ignored",
            "/tmp/problem.png",
            True,
            str(root_path),
            model=None,
            cfg=None,
        )
