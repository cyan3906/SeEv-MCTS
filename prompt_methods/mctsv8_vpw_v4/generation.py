from prompt_methods.mctsv8_vpw.generation import (
    _format_candidates,
    _format_history,
    _parse_candidate_response,
)
from prompt_methods.mctsv8.utils_call import generate_message
from .prompts import V4_DIVERSITY_PROMPT, V4_DIVERSITY_ROLES


def build_diversity_messages_v4(
    cfg, image_url, question, sub_questions, sub_answers, normal_candidates, depth
):
    history = _format_history(sub_questions, sub_answers)
    candidates = _format_candidates(normal_candidates)
    return [
        generate_message(
            cfg,
            V4_DIVERSITY_PROMPT.format(
                question=question,
                history=history,
                normal_candidates=candidates,
                role=role,
                depth=depth,
            ),
            image_url,
            step=depth,
        )
        for role in V4_DIVERSITY_ROLES
    ]


def generate_diverse_candidates_v4(
    cfg,
    image_url,
    model,
    question,
    sub_questions,
    sub_answers,
    normal_candidates,
    depth,
):
    groups = model.get_response_batch(
        build_diversity_messages_v4(
            cfg,
            image_url,
            question,
            sub_questions,
            sub_answers,
            normal_candidates,
            depth,
        ),
        n=1,
        continue_final_message=False,
    )
    candidates = []
    for responses in groups:
        if not responses:
            continue
        question_text, answer_text = _parse_candidate_response(responses[0], depth)
        if question_text and answer_text:
            candidates.append((question_text, answer_text))
    return candidates
