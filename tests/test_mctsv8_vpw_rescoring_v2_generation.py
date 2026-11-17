import json
import math
from types import SimpleNamespace

import pytest

from prompt_methods.mctsv8_vpw_rescoring_v2.generation import (
    aggregate_joint_rescoring_responses,
    build_joint_rescoring_messages,
    parse_joint_rescoring_response,
    score_candidates_joint,
)


def make_cfg(llm_name="Qwen2.5-VL-7B-Instruct"):
    return SimpleNamespace(
        llm=SimpleNamespace(name=llm_name, text_only="VL" not in llm_name),
        prompt_method=SimpleNamespace(attempt_num=3, return_num=10),
    )


def joint_response(evaluations, ranking):
    return json.dumps(
        {"evaluations": evaluations, "ranking": ranking},
        ensure_ascii=False,
    )


def evaluation(candidate_id, relevance, non_redundancy, progress, answer):
    return {
        "candidate_id": candidate_id,
        "relevance": relevance,
        "non_redundancy": non_redundancy,
        "progress": progress,
        "answer_correctness": answer,
    }


def test_joint_message_contains_history_and_all_indexed_candidates():
    messages = build_joint_rescoring_messages(
        make_cfg(),
        image_url="/tmp/problem.png",
        question="original problem",
        sub_questions=["history question"],
        sub_answers=["history answer"],
        candidates=[
            ("candidate question zero", "candidate answer zero"),
            ("candidate question one", "candidate answer one"),
        ],
    )

    rendered = json.dumps(messages, ensure_ascii=False)
    for expected in (
        "original problem",
        "history question",
        "history answer",
        "candidate_id",
        "candidate question zero",
        "candidate answer zero",
        "candidate question one",
        "candidate answer one",
        "relevance",
        "non_redundancy",
        "progress",
        "answer_correctness",
        "ranking",
    ):
        assert expected in rendered


def test_parser_keeps_valid_fields_and_complete_ranking():
    parsed = parse_joint_rescoring_response(
        "Result:\n```json\n"
        + joint_response(
            [
                evaluation(0, "YES", "no", "Yes", "NO"),
                evaluation(1, "No", "Yes", "Yes", "Yes"),
            ],
            [1, 0],
        )
        + "\n```",
        candidate_count=2,
    )

    assert parsed == {
        "evaluations": [
            {
                "relevance": True,
                "non_redundancy": False,
                "progress": True,
                "answer_correctness": False,
            },
            {
                "relevance": False,
                "non_redundancy": True,
                "progress": True,
                "answer_correctness": True,
            },
        ],
        "ranking": [1, 0],
    }


@pytest.mark.parametrize(
    "ranking",
    ([0, 0], [0], [0, 2], [0, "1"]),
)
def test_parser_rejects_incomplete_or_invalid_rankings(ranking):
    parsed = parse_joint_rescoring_response(
        joint_response(
            [
                evaluation(0, "Yes", "Yes", "Yes", "Yes"),
                evaluation(1, "Yes", "Yes", "Yes", "Yes"),
            ],
            ranking,
        ),
        candidate_count=2,
    )

    assert parsed["ranking"] is None


def test_missing_candidate_and_malformed_field_only_default_to_false():
    parsed = parse_joint_rescoring_response(
        joint_response(
            [evaluation(0, {"value": "Yes"}, "Yes", "Yes", "Yes")],
            [0, 1],
        ),
        candidate_count=2,
    )

    assert parsed["evaluations"][0] == {
        "relevance": False,
        "non_redundancy": True,
        "progress": True,
        "answer_correctness": True,
    }
    assert parsed["evaluations"][1] == {
        "relevance": False,
        "non_redundancy": False,
        "progress": False,
        "answer_correctness": False,
    }


def test_aggregation_uses_geometric_absolute_and_0307_final_score():
    responses = []
    for index in range(10):
        responses.append(
            joint_response(
                [
                    evaluation(
                        0,
                        "Yes" if index < 8 else "No",
                        "Yes" if index < 5 else "No",
                        "Yes" if index < 7 else "No",
                        "Yes" if index < 6 else "No",
                    ),
                    evaluation(1, "Yes", "Yes", "Yes", "Yes"),
                    evaluation(2, "No", "No", "No", "No"),
                ],
                [1, 0, 2],
            )
        )

    rewards = aggregate_joint_rescoring_responses(responses, candidate_count=3)
    expected_absolute = (0.8 * 0.5 * 0.7) ** (1 / 3)

    assert rewards[0]["relevance_reward"] == pytest.approx(0.8)
    assert rewards[0]["non_redundancy_reward"] == pytest.approx(0.5)
    assert rewards[0]["progress_reward"] == pytest.approx(0.7)
    assert rewards[0]["absolute_question_reward"] == pytest.approx(
        expected_absolute
    )
    assert rewards[0]["relative_rank_score"] == pytest.approx(0.5)
    assert rewards[0]["sub_question_reward"] == pytest.approx(
        0.3 * expected_absolute + 0.7 * 0.5
    )
    assert rewards[0]["sub_answer_reward"] == pytest.approx(0.6)
    assert rewards[1]["relative_rank_score"] == pytest.approx(1.0)
    assert rewards[2]["relative_rank_score"] == pytest.approx(0.0)


def test_invalid_rankings_and_single_candidate_use_neutral_relative_score():
    invalid = joint_response(
        [
            evaluation(0, "Yes", "Yes", "Yes", "Yes"),
            evaluation(1, "Yes", "Yes", "Yes", "Yes"),
        ],
        [0, 0],
    )
    invalid_rewards = aggregate_joint_rescoring_responses(
        [invalid] * 10,
        candidate_count=2,
    )
    single = joint_response(
        [evaluation(0, "Yes", "Yes", "Yes", "Yes")],
        [0],
    )
    single_reward = aggregate_joint_rescoring_responses(
        [single] * 10,
        candidate_count=1,
    )[0]

    assert [item["relative_rank_score"] for item in invalid_rewards] == [
        0.5,
        0.5,
    ]
    assert single_reward["relative_rank_score"] == 0.5


def test_terminal_candidate_keeps_sampled_dimensions_instead_of_forcing_one():
    response = joint_response(
        [evaluation(0, "No", "No", "No", "Yes")],
        [0],
    )

    reward = aggregate_joint_rescoring_responses(
        [response] * 3,
        candidate_count=1,
    )[0]

    assert reward["relevance_reward"] == 0.0
    assert reward["non_redundancy_reward"] == 0.0
    assert reward["progress_reward"] == 0.0
    assert reward["absolute_question_reward"] == 0.0
    assert reward["sub_question_reward"] == pytest.approx(0.35)
    assert reward["sub_answer_reward"] == pytest.approx(0.3)


class FakeJointModel:
    def __init__(self, group_count=1):
        self.calls = []
        self.group_count = group_count

    def get_response_batch(self, messages_batch, **kwargs):
        self.calls.append((messages_batch, kwargs))
        response = joint_response(
            [
                evaluation(0, "Yes", "Yes", "Yes", "Yes"),
                evaluation(1, "No", "No", "No", "No"),
            ],
            [0, 1],
        )
        return [[response] * 10 for _ in range(self.group_count)]


def test_score_candidates_uses_one_joint_message_and_preserves_input_order():
    model = FakeJointModel()
    candidates = [
        ("question zero", "answer zero"),
        ("question one", "answer one"),
    ]

    rewards = score_candidates_joint(
        make_cfg(),
        image_url="/tmp/problem.png",
        model=model,
        question="original problem",
        sub_questions=["history question"],
        sub_answers=["history answer"],
        candidates=candidates,
    )

    assert len(model.calls) == 1
    messages_batch, kwargs = model.calls[0]
    assert len(messages_batch) == 1
    assert kwargs == {"n": 10, "continue_final_message": False}
    rendered = json.dumps(messages_batch, ensure_ascii=False)
    assert rendered.index("question zero") < rendered.index("question one")
    assert len(rewards) == 2
    assert rewards[0]["relative_rank_score"] == 1.0
    assert rewards[1]["relative_rank_score"] == 0.0


def test_joint_batch_group_count_mismatch_raises():
    with pytest.raises(ValueError, match="expected 1, got 0"):
        score_candidates_joint(
            make_cfg(),
            image_url="/tmp/problem.png",
            model=FakeJointModel(group_count=0),
            question="original problem",
            sub_questions=[],
            sub_answers=[],
            candidates=[("question zero", "answer zero")],
        )

