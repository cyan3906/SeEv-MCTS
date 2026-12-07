"""v5 candidate generation + Python-solved sub-answers (see code_exec.py). v5 itself is untouched.

Two differences from prompt_methods/mctsv8_vpw_v5/generation.py:
  1. The "[Type A/B/C]" instruction is put at the START of the user message. v5 appends it to the last message,
     which is the pre-filled assistant turn ("Sub-question N:"); the model then only continues with
     "[Type X] <sub-question>" and never writes "Answer N:", so the candidate cannot be parsed and is dropped
     (measured: 7/20 candidates parsed, and some roots end up with none -> "produced no terminal answer").
  2. Normal candidates keep their model-written answers; a candidate whose executed Python result differs gets an
     extra sibling carrying the executed result. Diverse (reserve) candidates are left exactly as v5 produces them.
"""
from prompt_methods.mctsv8.prompts import (
    answer_prefix,
    overall_question_prefix,
    plan_prompt,
    question_prefix,
    subquestion_prefix,
)
from prompt_methods.mctsv8.utils_call import default_call, generate_message
from prompt_methods.mctsv8_vpw_v5.generation import (  # noqa: F401  (re-exported for the entry point)
    _parse_candidate_response,
    generate_diverse_candidates,
    score_candidates_batch_v5,
)

from .code_exec import solve_candidates

TYPE_INSTRUCTION = (
    "Prefix the new sub-question with exactly one type tag: [Type A], [Type B], or [Type C]. "
    "A=numeric/enumeration, B=symbolic algebra, C=geometry/proof/complex modeling.\n"
)


def generate_model_candidates(cfg, image_url, model, question, sub_questions, sub_answers, depth, width):
    """v5's normal candidate generation with the type instruction at the start of the user message."""
    user_prompt = TYPE_INSTRUCTION + "\n" + plan_prompt + question_prefix.format(question=question)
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
    responses = default_call(
        cfg, messages, model, "", "decompose question", n=width, continue_final_message=True, stop_token=stop_token
    )
    candidates = []
    for response in responses:
        q, a, t = _parse_candidate_response(assistant_prompt + response, depth)
        if q and a:
            candidates.append((q, a, t))
    return candidates


def generate_normal_candidates(cfg, image_url, model, question, sub_questions, sub_answers, depth, width):
    candidates = generate_model_candidates(
        cfg, image_url, model, question, sub_questions, sub_answers, depth, width
    )
    return solve_candidates(cfg, model, question, sub_questions, sub_answers, candidates, depth)
