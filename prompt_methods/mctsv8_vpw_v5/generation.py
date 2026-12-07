"""V5 candidate generation with explicit A/B/C solver-type tags."""

import re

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
from .prompts import V5_DIVERSITY_PROMPT, V5_DIVERSITY_ROLES, V5_PLAN_PROMPT
from .code_exec import CODE_ASSIST_PROMPT, execute_code_response


def _fallback_type(question):
    text = (question or "").lower()
    if any(word in text for word in ("triangle", "circle", "sphere", "angle", "diagram", "geometry", "tangent", "perpendicular", "prove", "show that")):
        return "C"
    if any(word in text for word in ("equation", "polynomial", "simplify", "factor", "root", "sqrt", "matrix", "complex", "expression", "solve", "fraction")):
        return "B"
    return "A"


def _parse_candidate_response(response, depth):
    marker_re = re.compile(
        rf"Sub-question\s*{depth}\s*(?:\[\s*Type\s*([ABC])\s*\])?\s*:\s*",
        re.I,
    )
    matches = list(marker_re.finditer(response or ""))
    if not matches:
        return "", "", ""
    marker = matches[-1]
    answer_re = re.compile(rf"Answer\s*{depth}\s*:\s*", re.I)
    answer_match = answer_re.search(response, marker.end())
    if answer_match is None:
        return "", "", ""
    question = response[marker.end():answer_match.start()].strip()
    answer = response[answer_match.end():].strip()
    solver_type = (marker.group(1) or "").upper()
    tag = re.match(r"^\[\s*Type\s*([ABC])\s*\]\s*", question, re.I)
    if tag:
        solver_type = tag.group(1).upper()
        question = question[tag.end():].strip()
    if solver_type not in {"A", "B", "C"}:
        solver_type = _fallback_type(question)
    return question.strip(), answer, solver_type


def _code_assist_candidate(cfg, image_url, model, question, answer, solver_type):
    """Try executable solving for A/B; return the original answer on fallback."""
    metadata = {
        "solver_type": solver_type,
        "code_assist_attempted": False,
        "code_execution": None,
    }
    if solver_type not in {"A", "B"} or not getattr(cfg.prompt_method, "code_assist", True):
        return answer, metadata
    metadata["code_assist_attempted"] = True
    prompt = CODE_ASSIST_PROMPT.format(question=question, answer=answer)
    messages = generate_message(cfg, prompt, image_url, text_only=True, step=0)
    if not messages:
        metadata["code_execution"] = {"success": False, "error": "message construction failed"}
        return answer, metadata
    responses = default_call(cfg, messages, model, [], "code assist", n=1)
    raw = responses[0] if responses else ""
    execution = execute_code_response(raw, getattr(cfg.prompt_method, "code_timeout_seconds", 8.0))
    execution["model_response"] = raw[-4000:]
    metadata["code_execution"] = execution
    if execution.get("success"):
        enriched = "[PYTHON_EXECUTED]\n" + execution["final_answer"]
        return enriched, metadata
    return answer, metadata


def generate_normal_candidates(cfg, image_url, model, question, sub_questions, sub_answers, depth, width):
    user_prompt = V5_PLAN_PROMPT.format(depth=depth) + "\n" + question_prefix.format(question=question)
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

    def parse_responses(raw_responses):
        parsed = []
        for response in raw_responses or []:
            q, a, t = _parse_candidate_response(assistant_prompt + response, depth)
            if q and a:
                a, metadata = _code_assist_candidate(cfg, image_url, model, q, a, t)
                parsed.append((q, a, t, metadata))
        return parsed

    candidates = parse_responses(responses)
    if not candidates:
        repair = (
            "FORMAT REPAIR: Your previous output was not parseable. "
            f"Output exactly one pair: Sub-question {depth}: [Type A/B/C] ... "
            f"then Answer {depth}: ... . Do not add any other text."
        )
        repair_messages = generate_message(
            cfg, user_prompt + "\n" + repair, image_url,
            assistant_prompt=assistant_prompt, step=depth,
        )
        if not repair_messages:
            return candidates
        repair_messages[-1]["content"] = repair_messages[-1]["content"] + "\n" + repair
        repaired = default_call(
            cfg, repair_messages, model, [], "decompose question format repair",
            n=width, continue_final_message=True, stop_token=stop_token,
        )
        candidates = parse_responses(repaired)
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
                a, metadata = _code_assist_candidate(cfg, image_url, model, q, a, t)
                result.append((q, a, t, metadata))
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

