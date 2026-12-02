import json
from types import SimpleNamespace

import pytest

from prompt_methods.mctsv8_vpw_rescoring.generation import (
    aggregate_rescoring_responses,
    build_rescoring_messages,
    parse_rescoring_response,
    score_candidates_batch,
)


def make_cfg(
    *,
    llm_name="Qwen2.5-VL-7B-Instruct",
    reward_prompt_batch_size=32,
):
    return SimpleNamespace(
        llm=SimpleNamespace(name=llm_name, text_only="VL" not in llm_name),
        prompt_method=SimpleNamespace(
            attempt_num=3,
            return_num=10,
            reward_prompt_batch_size=reward_prompt_batch_size,
        ),
    )


def render_messages(messages):
    return json.dumps(messages, ensure_ascii=False)


def test_rescoring_message_contains_full_history_and_current_pair():
    messages = build_rescoring_messages(
        make_cfg(),
        image_url="/tmp/problem.png",
        question="original problem",
        sub_questions=["history question one", "history question two"],
        sub_answers=["history answer one", "history answer two"],
        curr_sub_question="current candidate question",
        curr_sub_answer="current candidate answer",
    )

    rendered = render_messages(messages)
    assert "original problem" in rendered
    assert "history question one" in rendered
    assert "history answer one" in rendered
    assert "history question two" in rendered
    assert "history answer two" in rendered
    assert "current candidate question" in rendered
    assert "current candidate answer" in rendered


def test_text_only_and_multimodal_messages_keep_the_same_scoring_content():
    kwargs = dict(
        image_url="/tmp/problem.png",
        question="original problem",
        sub_questions=["history question"],
        sub_answers=["history answer"],
        curr_sub_question="current candidate question",
        curr_sub_answer="current candidate answer",
    )

    multimodal = render_messages(
        build_rescoring_messages(make_cfg(), **kwargs)
    )
    text_only = render_messages(
        build_rescoring_messages(
            make_cfg(llm_name="Qwen2.5-7B-Instruct"), **kwargs
        )
    )

    for expected in (
        "original problem",
        "history question",
        "history answer",
        "current candidate question",
        "current candidate answer",
        "relevance",
        "non_redundancy",
        "progress",
        "answer_correctness",
    ):
        assert expected in multimodal
        assert expected in text_only


def judgment(relevance, non_redundancy, progress, answer_correctness):
    return json.dumps(
        {
            "relevance": relevance,
            "non_redundancy": non_redundancy,
            "progress": progress,
            "answer_correctness": answer_correctness,
        }
    )


def test_ten_unified_responses_produce_four_independent_scores():
    responses = [
        judgment(
            "Yes" if index < 8 else "No",
            "Yes" if index < 5 else "No",
            "Yes" if index < 7 else "No",
            "Yes" if index < 6 else "No",
        )
        for index in range(10)
    ]

    result = aggregate_rescoring_responses(responses, is_terminal=False)

    assert result["relevance_reward"] == pytest.approx(0.8)
    assert result["non_redundancy_reward"] == pytest.approx(0.5)
    assert result["progress_reward"] == pytest.approx(0.7)
    assert result["sub_answer_reward"] == pytest.approx(0.6)


def test_weighted_subquestion_reward_uses_040402_formula():
    responses = [
        judgment(
            "Yes" if index < 8 else "No",
            "Yes" if index < 5 else "No",
            "Yes" if index < 7 else "No",
            "No",
        )
        for index in range(10)
    ]

    result = aggregate_rescoring_responses(responses, is_terminal=False)

    assert result["sub_question_reward"] == pytest.approx(0.7)


def test_malformed_one_field_does_not_corrupt_other_fields():
    responses = [judgment("Yes", "Yes", "Yes", "Yes") for _ in range(9)]
    responses.append(
        judgment("Maybe", "Yes", "Yes", "Yes")
    )

    result = aggregate_rescoring_responses(responses, is_terminal=False)

    assert result["relevance_reward"] == pytest.approx(0.9)
    assert result["non_redundancy_reward"] == pytest.approx(1.0)
    assert result["progress_reward"] == pytest.approx(1.0)
    assert result["sub_answer_reward"] == pytest.approx(1.0)


def test_json_code_fence_and_extra_text_are_parsed():
    parsed = parse_rescoring_response(
        "Result follows:\n```json\n"
        + judgment("YES", "no", "Yes", "NO")
        + "\n```\nDone."
    )

    assert parsed == {
        "relevance": True,
        "non_redundancy": False,
        "progress": True,
        "answer_correctness": False,
    }


def test_nested_malformed_field_does_not_hide_other_valid_fields():
    parsed = parse_rescoring_response(
        json.dumps(
            {
                "relevance": {"value": "Yes"},
                "non_redundancy": "Yes",
                "progress": "Yes",
                "answer_correctness": "Yes",
            }
        )
    )

    assert parsed == {
        "relevance": False,
        "non_redundancy": True,
        "progress": True,
        "answer_correctness": True,
    }


def test_braces_inside_malformed_string_do_not_hide_other_valid_fields():
    parsed = parse_rescoring_response(
        judgment("Maybe {uncertain}", "Yes", "Yes", "Yes")
    )

    assert parsed == {
        "relevance": False,
        "non_redundancy": True,
        "progress": True,
        "answer_correctness": True,
    }


def test_terminal_candidate_forces_question_dimensions_to_one():
    responses = [
        judgment(
            "No",
            "No",
            "No",
            "Yes" if index < 3 else "No",
        )
        for index in range(10)
    ]

    result = aggregate_rescoring_responses(responses, is_terminal=True)

    assert result["relevance_reward"] == 1.0
    assert result["non_redundancy_reward"] == 1.0
    assert result["progress_reward"] == 1.0
    assert result["sub_question_reward"] == 1.0
    assert result["sub_answer_reward"] == pytest.approx(0.3)


class FakeBatchModel:
    def __init__(self, response_group_count=None):
        self.calls = []
        self.response_group_count = response_group_count

    def get_response_batch(self, messages_batch, **kwargs):
        self.calls.append((messages_batch, kwargs))
        group_count = (
            len(messages_batch)
            if self.response_group_count is None
            else self.response_group_count
        )
        response = judgment("Yes", "Yes", "Yes", "Yes")
        return [[response] * 10 for _ in range(group_count)]


def test_score_candidates_uses_one_message_per_candidate_in_one_batch():
    model = FakeBatchModel()
    candidates = [("question one", "answer one"), ("question two", "answer two"), ("question three", "answer three")]

    rewards = score_candidates_batch(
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
    assert len(messages_batch) == len(candidates)
    assert kwargs == {"n": 10, "continue_final_message": False}
    assert len(rewards) == len(candidates)
    assert all(reward["sub_question_reward"] == 1.0 for reward in rewards)
    assert all(reward["sub_answer_reward"] == 1.0 for reward in rewards)


def test_batch_response_count_mismatch_raises():
    model = FakeBatchModel(response_group_count=1)

    with pytest.raises(ValueError, match="expected 2, got 1"):
        score_candidates_batch(
            make_cfg(),
            image_url="/tmp/problem.png",
            model=model,
            question="original problem",
            sub_questions=[],
            sub_answers=[],
            candidates=[("question one", "answer one"), ("question two", "answer two")],
        )
