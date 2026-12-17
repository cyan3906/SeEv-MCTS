"""v5 candidate generation + Python-solved sub-answers - Qwen30B adapted.

Qwen30B-specific version with adapted prompts for better compatibility.
Uses local prompts_qwen30b.py instead of shared mctsv8/prompts.py.
"""
from prompt_methods.mctsv8_vpw_v5_2_qwen30b.prompts_qwen30b import (
    answer_prefix,
    overall_question_prefix,
    plan_prompt,
    question_prefix,
    subquestion_prefix,
)
from prompt_methods.mctsv8.utils_call import default_call, generate_message
from prompt_methods.mctsv8_vpw_v5.generation import (
    generate_diverse_candidates,
    score_candidates_batch_v5,
)
# Use Qwen30B-specific parsing
from prompt_methods.mctsv8_vpw_v5_2_qwen30b.parsing_qwen30b import _parse_candidate_response_qwen30b as _parse_candidate_response

from prompt_methods.mctsv8_vpw_v5_code.code_exec import solve_candidates

TYPE_INSTRUCTION = (
    "Prefix the new sub-question with exactly one type tag: [Type A], [Type B], or [Type C]. "
    "A=numeric/enumeration, B=symbolic algebra, C=geometry/proof/complex modeling.\n"
)


def generate_model_candidates(cfg, image_url, model, question, sub_questions, sub_answers, depth, width):
    """v5's normal candidate generation with the type instruction at the start of the user message."""
    print(f"\n{'='*70}")
    print(f"[GEN_FULL DEBUG] generate_model_candidates CALLED!")
    print(f"[GEN_FULL DEBUG] depth={depth}, width={width}")
    print(f"[GEN_FULL DEBUG] question={question[:100] if question else 'None'}")
    print(f"{'='*70}\n")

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

    print(f"[GEN_FULL DEBUG] Got {len(responses)} responses from API")
    if responses:
        print(f"[GEN_FULL DEBUG] First response (300 chars): {responses[0][:300]}")

    candidates = []
    for response in responses:
        q, a, t = _parse_candidate_response(assistant_prompt + response, depth)
        print(f"[GEN_FULL DEBUG] Parsed result: q={bool(q)}, a={bool(a)}, t={t}")
        if q and a:
            candidates.append((q, a, t))

    print(f"[GEN_FULL DEBUG] Returning {len(candidates)} candidates\n")
    return candidates


def generate_normal_candidates(cfg, image_url, model, question, sub_questions, sub_answers, depth, width):
    candidates = generate_model_candidates(
        cfg, image_url, model, question, sub_questions, sub_answers, depth, width
    )
    return solve_candidates(cfg, model, question, sub_questions, sub_answers, candidates, depth)
