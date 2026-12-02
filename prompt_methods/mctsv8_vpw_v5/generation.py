"""V5 candidate generation with explicit A/B/C solver-type tags."""

from prompt_methods.mctsv8_vpw.generation import (
    _format_candidates,
    _format_history,
    score_candidates_batch,
)
from prompt_methods.mctsv8.utils_call import default_call, generate_message
from prompt_methods.mctsv8.prompts import (
    answer_prefix,
    overall_question_prefix,
    plan_prompt,
    question_prefix,
    subquestion_prefix,
)
from .prompts import V5_DIVERSITY_PROMPT, V5_DIVERSITY_ROLES


def _fallback_type(question):
    text = (question or "").lower()
    if any(word in text for word in ("triangle", "circle", "sphere", "angle", "diagram", "geometry", "tangent", "perpendicular", "prove", "show that")):
        return "C"
    if any(word in text for word in ("equation", "polynomial", "simplify", "factor", "root", "sqrt", "matrix", "complex", "expression", "solve", "fraction")):
        return "B"
    return "A"


def _parse_candidate_response(response, depth):
    marker = f"Sub-question {depth}:"
    answer_marker = f"Answer {depth}:"
    start = response.rfind(marker)
    if start < 0:
        return "", "", ""
    answer_start = response.find(answer_marker, start)
    if answer_start < 0:
        return "", "", ""
    question = response[start + len(marker):answer_start].strip()
    answer = response[answer_start + len(answer_marker):].strip()
    solver_type = ""
    if question.startswith("[Type ") and "]" in question:
        prefix, question = question.split("]", 1)
        solver_type = prefix.replace("[Type ", "").strip().upper()
    if solver_type not in {"A", "B", "C"}:
        solver_type = _fallback_type(question)
    return question.strip(), answer, solver_type


def generate_normal_candidates(cfg, image_url, model, question, sub_questions, sub_answers, depth, width):
    user_prompt = plan_prompt + question_prefix.format(question=question)
    assistant_prompt = ""
    for index, sub_question in enumerate(sub_questions, start=1):
        assistant_prompt += f"{subquestion_prefix.format(step=index, subquestion=sub_question)}\n"
        assistant_prompt += f"{answer_prefix.format(step=index, answer=sub_answers[index - 1])}\n\n"
    if depth == cfg.prompt_method.decompose_question_num:
        assistant_prompt += overall_question_prefix.format(step=depth, overall_question="")
    else:
        assistant_prompt += subquestion_prefix.format(step=depth, subquestion="").strip()
    stop_token = subquestion_prefix.format(step=depth + 1, subquestion="").strip()
    messages = generate_message(cfg, user_prompt, image_url, assistant_prompt=assistant_prompt, step=depth)
    type_instruction = "\nPrefix the new sub-question with exactly one type tag: [Type A], [Type B], or [Type C]. A=numeric/enumeration, B=symbolic algebra, C=geometry/proof/complex modeling.\n"
    messages[-1]["content"] = messages[-1]["content"] + type_instruction
    responses = default_call(cfg, messages, model, "", "decompose question", n=width, continue_final_message=True, stop_token=stop_token)
    candidates = []
    for response in responses:
        q, a, t = _parse_candidate_response(assistant_prompt + response, depth)
        if q and a:
            candidates.append((q, a, t))
    return candidates


def generate_diverse_candidates(cfg, image_url, model, question, sub_questions, sub_answers, normal_candidates, depth):
    history = _format_history(sub_questions, sub_answers)
    candidates_text = _format_candidates([(q, a) for q, a, *_ in normal_candidates])
    messages = [generate_message(cfg, V5_DIVERSITY_PROMPT.format(question=question, history=history, normal_candidates=candidates_text, role=role, depth=depth), image_url, step=depth) for role in V5_DIVERSITY_ROLES]
    groups = model.get_response_batch(messages, n=1, continue_final_message=False)
    result = []
    for responses in groups:
        if responses:
            q, a, t = _parse_candidate_response(responses[0], depth)
            if q and a:
                result.append((q, a, t))
    return result


def score_candidates_batch_v5(cfg, image_url, model, question, sub_questions, sub_answers, candidates):
    return score_candidates_batch(
        cfg,
        image_url,
        model,
        question,
        sub_questions,
        sub_answers,
        [(q, a) for q, a, *_ in candidates],
    )

