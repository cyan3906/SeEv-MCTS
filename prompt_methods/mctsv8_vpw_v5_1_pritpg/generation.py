from prompt_methods.mctsv8_vpw_v5.generation import (
    _code_assist_candidate,
    _format_candidates,
    _format_history,
    _parse_candidate_response,
    score_candidates_batch_v5,
)
from prompt_methods.mctsv8.utils_call import (
    answer_prefix,
    default_call,
    generate_message,
    overall_question_prefix,
    question_prefix,
    subquestion_prefix,
)
from prompt_methods.mctsv8_vpw_v5.generation import (
    generate_normal_candidates as _generate_v5_normal_candidates,
)
from .prompts import (
    PRITPG_PLAN_PROMPT,
    V51_DIVERSITY_PROMPT,
    V51_DIVERSITY_ROLE,
    V51_FINAL_ASSISTANT,
    V51_FINAL_PROMPT,
)
import prompt_methods.mctsv8_vpw_v5.generation as _v5_generation


def generate_normal_candidates(
    cfg,
    image_url,
    model,
    question,
    sub_questions,
    sub_answers,
    depth,
    width,
):
    max_depth = cfg.prompt_method.decompose_question_num
    if depth < max_depth:
        _v5_generation.V5_PLAN_PROMPT = PRITPG_PLAN_PROMPT
        return _generate_v5_normal_candidates(
            cfg,
            image_url,
            model,
            question,
            sub_questions,
            sub_answers,
            depth,
            width=2,
        )

    history = _format_history(sub_questions, sub_answers)
    user_prompt = (
        V51_FINAL_PROMPT
        + "\nOriginal problem:\n"
        + question_prefix.format(question=question)
        + "\n\nVerified reasoning history:\n"
        + history
    )
    assistant_prompt = V51_FINAL_ASSISTANT.format(
        depth=depth,
        question=question,
    )
    messages = generate_message(
        cfg,
        user_prompt,
        image_url,
        text_only=True,
        assistant_prompt=assistant_prompt,
        step=depth,
    )
    if not messages:
        return []

    responses = default_call(
        cfg,
        messages,
        model,
        [],
        "v5.1 forced final answer",
        n=1,
        continue_final_message=True,
    )
    candidates = []
    for response in responses or []:
        q, a, solver_type = _parse_candidate_response(
            assistant_prompt + response,
            depth,
        )
        if q and a:
            a, metadata = _code_assist_candidate(
                cfg,
                image_url,
                model,
                q,
                a,
                solver_type,
            )
            candidates.append((q, a, solver_type, metadata))
    return candidates[:1]


def generate_diverse_candidates(
    cfg,
    image_url,
    model,
    question,
    sub_questions,
    sub_answers,
    normal_candidates,
    depth,
):
    history = _format_history(sub_questions, sub_answers)
    candidates_text = _format_candidates(
        [(q, a) for q, a, *_ in normal_candidates]
    )
    prompt = V51_DIVERSITY_PROMPT.format(
        question=question,
        history=history,
        normal_candidates=candidates_text,
        role=V51_DIVERSITY_ROLE,
        depth=depth,
    )
    messages = generate_message(cfg, prompt, image_url, step=depth)
    if not messages:
        return []

    responses = default_call(
        cfg,
        messages,
        model,
        [],
        "v5.1 diversity candidate",
        n=1,
    )
    result = []
    for response in responses or []:
        q, a, solver_type = _parse_candidate_response(response, depth)
        if q and a:
            a, metadata = _code_assist_candidate(
                cfg,
                image_url,
                model,
                q,
                a,
                solver_type,
            )
            result.append((q, a, solver_type, metadata))
    return result[:1]
