import json
import math
import re

from prompt_methods.mctsv8.prompts import (
    answer_prefix,
    question_prefix,
    subquestion_prefix,
)
from prompt_methods.mctsv8.utils_call import generate_message

from .prompts import JOINT_RESCORING_PROMPT


RESCORING_KEYS = (
    "relevance",
    "non_redundancy",
    "progress",
    "answer_correctness",
)
RESCORING_SAMPLE_COUNT = 10
ABSOLUTE_SCORE_WEIGHT = 0.3
RELATIVE_SCORE_WEIGHT = 0.7
NEUTRAL_RELATIVE_SCORE = 0.5


def build_joint_rescoring_messages(
    cfg,
    image_url,
    question,
    sub_questions,
    sub_answers,
    candidates,
):
    user_prompt = (
        JOINT_RESCORING_PROMPT
        + question_prefix.format(question=question)
        + "\n"
    )
    for index, (sub_question, sub_answer) in enumerate(
        zip(sub_questions, sub_answers), start=1
    ):
        user_prompt += (
            f"{subquestion_prefix.format(step=index, subquestion=sub_question)}\n"
            f"{answer_prefix.format(step=index, answer=sub_answer)}\n"
        )

    step = len(sub_questions) + 1
    user_prompt += "Candidates to compare:\n"
    for candidate_id, (candidate_question, candidate_answer) in enumerate(
        candidates
    ):
        user_prompt += (
            f"candidate_id: {candidate_id}\n"
            f"Candidate {subquestion_prefix.format(step=step, subquestion=candidate_question)}\n"
            f"Candidate {answer_prefix.format(step=step, answer=candidate_answer)}\n"
        )
    return generate_message(cfg, user_prompt, image_url, step=step)


def _empty_evaluation():
    return {key: False for key in RESCORING_KEYS}


def _first_json_object(text):
    raw_text = "" if text is None else str(text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw_text):
        try:
            candidate, _ = decoder.raw_decode(raw_text, idx=match.start())
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(candidate, dict):
            return candidate
    return None


def parse_joint_rescoring_response(text, candidate_count):
    evaluations = [_empty_evaluation() for _ in range(candidate_count)]
    payload = _first_json_object(text)
    if payload is None:
        return {"evaluations": evaluations, "ranking": None}

    raw_evaluations = payload.get("evaluations")
    if isinstance(raw_evaluations, list):
        seen = set()
        for item in raw_evaluations:
            if not isinstance(item, dict):
                continue
            candidate_id = item.get("candidate_id")
            if (
                isinstance(candidate_id, bool)
                or not isinstance(candidate_id, int)
                or not 0 <= candidate_id < candidate_count
                or candidate_id in seen
            ):
                continue
            seen.add(candidate_id)
            evaluations[candidate_id] = {
                key: (
                    isinstance(item.get(key), str)
                    and item[key].casefold() == "yes"
                )
                for key in RESCORING_KEYS
            }

    ranking = payload.get("ranking")
    valid_ranking = (
        isinstance(ranking, list)
        and len(ranking) == candidate_count
        and all(
            isinstance(candidate_id, int)
            and not isinstance(candidate_id, bool)
            for candidate_id in ranking
        )
        and set(ranking) == set(range(candidate_count))
    )
    return {
        "evaluations": evaluations,
        "ranking": list(ranking) if valid_ranking else None,
    }


def _relative_scores(ranking, candidate_count):
    if candidate_count <= 1 or ranking is None:
        return [NEUTRAL_RELATIVE_SCORE] * candidate_count
    denominator = candidate_count - 1
    scores = [0.0] * candidate_count
    for rank, candidate_id in enumerate(ranking):
        scores[candidate_id] = 1.0 - rank / denominator
    return scores


def aggregate_joint_rescoring_responses(responses, candidate_count):
    if candidate_count == 0:
        return []
    normalized_responses = list(responses[:RESCORING_SAMPLE_COUNT])
    normalized_responses.extend(
        [None] * (RESCORING_SAMPLE_COUNT - len(normalized_responses))
    )
    parsed = [
        parse_joint_rescoring_response(response, candidate_count)
        for response in normalized_responses
    ]

    relative_totals = [0.0] * candidate_count
    component_totals = [
        {key: 0 for key in RESCORING_KEYS}
        for _ in range(candidate_count)
    ]
    for sample in parsed:
        for candidate_id, evaluation in enumerate(sample["evaluations"]):
            for key in RESCORING_KEYS:
                component_totals[candidate_id][key] += evaluation[key]
        for candidate_id, score in enumerate(
            _relative_scores(sample["ranking"], candidate_count)
        ):
            relative_totals[candidate_id] += score

    rewards = []
    for candidate_id in range(candidate_count):
        scores = {
            key: component_totals[candidate_id][key]
            / RESCORING_SAMPLE_COUNT
            for key in RESCORING_KEYS
        }
        absolute_score = math.pow(
            scores["relevance"]
            * scores["non_redundancy"]
            * scores["progress"],
            1.0 / 3.0,
        )
        relative_score = (
            relative_totals[candidate_id] / RESCORING_SAMPLE_COUNT
        )
        final_score = (
            ABSOLUTE_SCORE_WEIGHT * absolute_score
            + RELATIVE_SCORE_WEIGHT * relative_score
        )
        answer_score = scores["answer_correctness"]
        rewards.append(
            {
                "relevance_reward": scores["relevance"],
                "non_redundancy_reward": scores["non_redundancy"],
                "progress_reward": scores["progress"],
                "absolute_question_reward": absolute_score,
                "relative_rank_score": relative_score,
                "sub_question_reward": final_score,
                "sub_answer_reward": answer_score,
                "base_sub_answer_reward": answer_score,
                "p3pro_applied": False,
            }
        )
    return rewards


def score_candidates_joint(
    cfg,
    image_url,
    model,
    question,
    sub_questions,
    sub_answers,
    candidates,
):
    if not candidates:
        return []

    messages = build_joint_rescoring_messages(
        cfg,
        image_url,
        question,
        sub_questions,
        sub_answers,
        candidates,
    )
    for attempt in range(cfg.prompt_method.attempt_num):
        try:
            response_groups = model.get_response_batch(
                [messages],
                n=RESCORING_SAMPLE_COUNT,
                continue_final_message=False,
            )
            break
        except Exception:
            if attempt == cfg.prompt_method.attempt_num - 1:
                raise

    if len(response_groups) != 1:
        raise ValueError(
            "Joint rescoring count mismatch: "
            f"expected 1, got {len(response_groups)}"
        )
    return aggregate_joint_rescoring_responses(
        response_groups[0],
        candidate_count=len(candidates),
    )

