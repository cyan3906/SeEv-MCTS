import json
import re

from prompt_methods.mctsv8.prompts import (
    answer_prefix,
    question_prefix,
    subquestion_prefix,
)
from prompt_methods.mctsv8.utils_call import generate_message, is_terminal_question

from .prompts import RESCORING_PROMPT


RESCORING_KEYS = (
    "relevance",
    "non_redundancy",
    "progress",
    "answer_correctness",
)
RESCORING_SAMPLE_COUNT = 10


def build_rescoring_messages(
    cfg,
    image_url,
    question,
    sub_questions,
    sub_answers,
    curr_sub_question,
    curr_sub_answer,
):
    user_prompt = RESCORING_PROMPT + question_prefix.format(question=question) + "\n"
    for index, (sub_question, sub_answer) in enumerate(
        zip(sub_questions, sub_answers), start=1
    ):
        user_prompt += (
            f"{subquestion_prefix.format(step=index, subquestion=sub_question)}\n"
            f"{answer_prefix.format(step=index, answer=sub_answer)}\n"
        )

    step = len(sub_questions) + 1
    user_prompt += (
        f"Current {subquestion_prefix.format(step=step, subquestion=curr_sub_question)}\n"
        f"Current {answer_prefix.format(step=step, answer=curr_sub_answer)}"
    )
    return generate_message(cfg, user_prompt, image_url, step=step)


def parse_rescoring_response(text: str) -> dict[str, bool]:
    result = {key: False for key in RESCORING_KEYS}
    raw_text = "" if text is None else str(text)
    decoder = json.JSONDecoder()
    payload = None
    for match in re.finditer(r"\{", raw_text):
        try:
            candidate, _ = decoder.raw_decode(raw_text, idx=match.start())
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(candidate, dict):
            payload = candidate
            break
    if payload is None:
        return result

    for key in RESCORING_KEYS:
        value = payload.get(key)
        result[key] = isinstance(value, str) and value.casefold() == "yes"
    return result


def aggregate_rescoring_responses(
    responses: list[str], is_terminal: bool
) -> dict[str, float | bool]:
    parsed = [parse_rescoring_response(response) for response in responses]
    scores = {
        key: sum(item[key] for item in parsed) / RESCORING_SAMPLE_COUNT
        for key in RESCORING_KEYS
    }

    if is_terminal:
        relevance_reward = 1.0
        non_redundancy_reward = 1.0
        progress_reward = 1.0
        sub_question_reward = 1.0
    else:
        relevance_reward = scores["relevance"]
        non_redundancy_reward = scores["non_redundancy"]
        progress_reward = scores["progress"]
        sub_question_reward = (
            0.4 * relevance_reward
            + 0.4 * progress_reward
            + 0.2 * non_redundancy_reward
        )

    sub_answer_reward = scores["answer_correctness"]
    return {
        "relevance_reward": relevance_reward,
        "non_redundancy_reward": non_redundancy_reward,
        "progress_reward": progress_reward,
        "sub_question_reward": sub_question_reward,
        "sub_answer_reward": sub_answer_reward,
        "base_sub_answer_reward": sub_answer_reward,
        "p3pro_applied": False,
    }


def score_candidates_batch(
    cfg,
    image_url,
    model,
    question,
    sub_questions,
    sub_answers,
    candidates,
) -> list[dict[str, float | bool]]:
    if not candidates:
        return []

    messages_batch = [
        build_rescoring_messages(
            cfg,
            image_url,
            question,
            sub_questions,
            sub_answers,
            candidate_question,
            candidate_answer,
        )
        for candidate_question, candidate_answer in candidates
    ]
    batch_size = max(
        1,
        int(
            getattr(
                cfg.prompt_method,
                "reward_prompt_batch_size",
                len(messages_batch),
            )
        ),
    )

    rewards = []
    for start in range(0, len(messages_batch), batch_size):
        message_chunk = messages_batch[start : start + batch_size]
        candidate_chunk = candidates[start : start + batch_size]
        for attempt in range(cfg.prompt_method.attempt_num):
            try:
                response_groups = model.get_response_batch(
                    message_chunk,
                    n=RESCORING_SAMPLE_COUNT,
                    continue_final_message=False,
                )
                break
            except Exception:
                if attempt == cfg.prompt_method.attempt_num - 1:
                    raise

        if len(response_groups) != len(message_chunk):
            raise ValueError(
                "Batched rescoring count mismatch: "
                f"expected {len(message_chunk)}, got {len(response_groups)}"
            )

        rewards.extend(
            aggregate_rescoring_responses(
                responses,
                is_terminal=is_terminal_question(question, candidate_question),
            )
            for (candidate_question, _), responses in zip(
                candidate_chunk, response_groups
            )
        )
    return rewards
