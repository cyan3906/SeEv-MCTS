"""v5.2 candidate generation with a deterministic terminal-generation variant.

Only the final decomposition step is changed in v5.3: each generation retry asks
for one candidate at temperature 0.1. All earlier steps and scoring remain v5.2.
"""

from prompt_methods.mctsv8.prompts import (
    answer_prefix,
    overall_question_prefix,
    plan_prompt,
    question_prefix,
    subquestion_prefix,
)
from prompt_methods.mctsv8.utils_call import generate_message
from prompt_methods.mctsv8_vpw_v5_code.code_exec import solve_candidates
from prompt_methods.mctsv8_vpw_v5_code.generation import generate_model_candidates
from prompt_methods.mctsv8_vpw_v5_2 import generation as _v52

_parse_candidate_response = _v52._parse_candidate_response
score_candidates_batch_v5 = _v52.score_candidates_batch_v5
generate_diverse_candidates = _v52.generate_diverse_candidates


def _retries(cfg):
    return int(getattr(cfg.prompt_method, "candidate_gen_retries", 2))


def _terminal_model_candidates(cfg, image_url, model, question, sub_questions, sub_answers, depth):
    """Generate exactly one terminal candidate using a per-request temperature override."""
    user_prompt = plan_prompt + question_prefix.format(question=question)
    assistant_prompt = ""
    for index, sub_question in enumerate(sub_questions, start=1):
        assistant_prompt += f"{subquestion_prefix.format(step=index, subquestion=sub_question)}\n"
        assistant_prompt += f"{answer_prefix.format(step=index, answer=sub_answers[index - 1])}\n\n"
    assistant_prompt += overall_question_prefix.format(step=depth, overall_question="")
    stop_token = subquestion_prefix.format(step=depth + 1, subquestion="").strip()
    messages = generate_message(
        cfg, user_prompt, image_url, assistant_prompt=assistant_prompt, step=depth
    )
    type_instruction = (
        "\nPrefix the new sub-question with exactly one type tag: [Type A], [Type B], or [Type C]. "
        "A=numeric/enumeration, B=symbolic algebra, C=geometry/proof/complex modeling.\n"
    )
    messages[-1]["content"] = messages[-1]["content"] + type_instruction

    # DeepSeek_Model (the v5 runner's API model) accepts this optional per-request
    # parameter. Keeping it on the request avoids changing temperature globally.
    response = None
    for attempt in range(int(cfg.prompt_method.attempt_num)):
        try:
            response = model.get_response(
                messages=messages,
                json_format=None,
                n=1,
                continue_final_message=True,
                stop_token=stop_token,
                temperature=0.1,
            ).get("response", [])
            break
        except Exception:
            if attempt == int(cfg.prompt_method.attempt_num) - 1:
                return []
    candidates = []
    for text in response or []:
        q, a, t = _parse_candidate_response(assistant_prompt + text, depth)
        if q and a:
            candidates.append((q, a, t))
    return candidates[:1]


def generate_normal_candidates(cfg, image_url, model, question, sub_questions, sub_answers, depth, width):
    if depth != cfg.prompt_method.decompose_question_num:
        return _v52.generate_normal_candidates(
            cfg, image_url, model, question, sub_questions, sub_answers, depth, width
        )

    candidates = []
    for _ in range(_retries(cfg) + 1):
        candidates = _terminal_model_candidates(
            cfg, image_url, model, question, sub_questions, sub_answers, depth
        )
        if candidates:
            break
    # Preserve v5.2's Python-check behavior, including its own retry loop.
    return solve_candidates(cfg, model, question, sub_questions, sub_answers, candidates, depth)

