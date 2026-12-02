import math
import pickle
from types import SimpleNamespace

import pytest

import prompt_methods.mctsv8_vpw_rescoring_v2.chartqa_mcts as v2_chart
from prompt_methods.mctsv8_vpw_rescoring.chartqa_mcts import (
    RescoringVPWReasoningNode,
)
from prompt_methods.mctsv8_vpw_rescoring_v2.chartqa_mcts import (
    RescoringV2VPWReasoningNode,
    mcts_forward_vpw_rescoring_v2,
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
        r0=0.545,
        r1=0.6,
        relevance_reward=0.8,
        non_redundancy_reward=0.5,
        progress_reward=0.7,
        absolute_question_reward=0.65,
        relative_rank_score=0.5,
        base_sub_answer_reward=0.6,
        p3pro_applied=False,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )
    kwargs.update(overrides)
    return RescoringV2VPWReasoningNode(**kwargs)


def reward_dict(**overrides):
    reward = {
        "relevance_reward": 0.8,
        "non_redundancy_reward": 0.5,
        "progress_reward": 0.7,
        "absolute_question_reward": 0.65,
        "relative_rank_score": 0.5,
        "sub_question_reward": 0.545,
        "sub_answer_reward": 0.6,
        "base_sub_answer_reward": 0.6,
        "p3pro_applied": False,
    }
    reward.update(overrides)
    return reward


def test_v2_node_keeps_absolute_relative_and_component_scores():
    node = make_node()

    assert node.relevance_reward == 0.8
    assert node.non_redundancy_reward == 0.5
    assert node.progress_reward == 0.7
    assert node.absolute_question_reward == 0.65
    assert node.relative_rank_score == 0.5
    assert node.sub_question_reward == 0.545
    assert node.sub_answer_reward == 0.6
    assert node.reward == pytest.approx(math.sqrt(0.545 * 0.6))


def test_terminal_child_keeps_sampled_scores_instead_of_forcing_one():
    root = RescoringV2VPWReasoningNode(
        question="main problem",
        sub_questions=[],
        sub_answers=[],
        depth=1,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )
    terminal = root._build_child(
        ("Now we can answer the question: final?", "The answer is A"),
        reward_dict(
            relevance_reward=0.0,
            non_redundancy_reward=0.0,
            progress_reward=0.0,
            absolute_question_reward=0.0,
            relative_rank_score=0.5,
            sub_question_reward=0.35,
            sub_answer_reward=0.3,
            base_sub_answer_reward=0.3,
        ),
        "normal",
    )

    assert terminal.is_terminal
    assert terminal.relevance_reward == 0.0
    assert terminal.non_redundancy_reward == 0.0
    assert terminal.progress_reward == 0.0
    assert terminal.absolute_question_reward == 0.0
    assert terminal.relative_rank_score == 0.5
    assert terminal.sub_question_reward == 0.35
    assert terminal.sub_answer_reward == 0.3


def test_expansion_jointly_scores_normal_and_reserve_candidates(monkeypatch):
    score_batches = []
    monkeypatch.setattr(
        v2_chart,
        "generate_normal_candidates",
        lambda *args, width, **kwargs: [
            (f"normal question {index}", f"normal answer {index}")
            for index in range(width)
        ],
    )
    monkeypatch.setattr(
        v2_chart,
        "generate_diverse_candidates",
        lambda *args, **kwargs: [
            (f"diverse question {index}", f"diverse answer {index}")
            for index in range(3)
        ],
    )

    def fake_score(*args, candidates, **kwargs):
        score_batches.append(list(candidates))
        return [
            reward_dict(relative_rank_score=1.0 - index / 7)
            for index, _ in enumerate(candidates)
        ]

    monkeypatch.setattr(v2_chart, "score_candidates_joint", fake_score)
    root = RescoringV2VPWReasoningNode(
        question="main problem",
        sub_questions=[],
        sub_answers=[],
        depth=1,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )

    visible = root.find_children()

    assert len(score_batches) == 1
    assert len(score_batches[0]) == 8
    assert score_batches[0][0][0] == "normal question 0"
    assert score_batches[0][-1][0] == "diverse question 2"
    assert len(visible) == 5
    assert len(root.reserve_pool) == 3
    assert all(isinstance(node, RescoringV2VPWReasoningNode) for node in visible)
    assert visible[0].relative_rank_score == 1.0
    assert root.reserve_pool[0].generation_source == "divgen"


def test_pickle_and_tree_audit_keep_all_v2_scores():
    root = RescoringV2VPWReasoningNode(
        question="main problem",
        sub_questions=[],
        sub_answers=[],
        depth=1,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )
    visible = make_node(parent=root, generation_source="normal")
    reserve = make_node(
        parent=root,
        generation_source="divgen",
        relative_rank_score=0.25,
        r0=0.37,
    )
    root.children = [visible]
    root.reserve_pool = [reserve]
    mcts = VPWMCTS()
    mcts.root = root
    mcts.children[root] = root.children

    restored = pickle.loads(pickle.dumps(visible))
    audit = v2_chart._tree_audit(root, mcts)
    rows = {row["generation_source"]: row for row in audit if row["depth"] == 2}

    assert restored.absolute_question_reward == 0.65
    assert restored.relative_rank_score == 0.5
    assert rows["normal"]["absolute_question_reward"] == 0.65
    assert rows["normal"]["relative_rank_score"] == 0.5
    assert rows["normal"]["sub_question_reward"] == 0.545
    assert rows["divgen"]["relative_rank_score"] == 0.25


def write_checkpoint(tmp_path, root):
    mcts = VPWMCTS()
    mcts.root = root
    mcts.children[root] = root.children
    mcts_path = tmp_path / "samplemcts.pkl"
    root_path = tmp_path / "sample.pkl"
    mcts_path.write_bytes(pickle.dumps(mcts))
    root_path.write_bytes(pickle.dumps(root))
    return root_path


def test_forward_returns_existing_vote_contract_for_v2_checkpoint(tmp_path):
    root = RescoringV2VPWReasoningNode(
        question="main problem",
        sub_questions=[],
        sub_answers=[],
        depth=1,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )
    terminal = make_node(
        parent=root,
        sub_questions=["Now we can answer the question: final?"],
        sub_answers=["The answer is A"],
        r0=0.35,
        r1=0.8,
        absolute_question_reward=0.0,
        relative_rank_score=0.5,
    )
    root.children = [terminal]
    root_path = write_checkpoint(tmp_path, root)

    result = mcts_forward_vpw_rescoring_v2(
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
    terminal_rows = [
        row for row in result["memory"]["vpw_tree_audit"] if row["depth"] == 2
    ]
    assert terminal_rows[0]["relative_rank_score"] == 0.5


@pytest.mark.parametrize("node_class", [VPWReasoningNode, RescoringVPWReasoningNode])
def test_resume_rejects_legacy_and_v1_roots(tmp_path, node_class):
    root = node_class(
        question="main problem",
        sub_questions=[],
        sub_answers=[],
        depth=1,
        cfg=make_cfg(),
        model=object(),
        image_url="/tmp/problem.png",
    )
    root_path = write_checkpoint(tmp_path, root)

    with pytest.raises(TypeError, match="RescoringV2VPWReasoningNode"):
        mcts_forward_vpw_rescoring_v2(
            "ignored",
            "/tmp/problem.png",
            True,
            str(root_path),
            model=None,
            cfg=None,
        )

