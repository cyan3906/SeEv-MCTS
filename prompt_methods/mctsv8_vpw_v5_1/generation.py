"""v5.1 candidate generation.

Differences from prompt_methods/mctsv8_vpw_v5_code/generation.py:
  * if a generation call yields 0 parsable candidates it is repeated (cfg.prompt_method.candidate_gen_retries,
    default 2 retries). Without this a node whose answer-less samples all fail to parse becomes a dead end and the
    rollout ends without a terminal node;
  * the number of diverse candidates is a parameter (v5 always asks for all 3 roles).
The type-tag instruction fix and the Python solving step are reused unchanged from v5_code.
"""
from prompt_methods.mctsv8_vpw.generation import _format_candidates, _format_history
from prompt_methods.mctsv8.utils_call import generate_message
from prompt_methods.mctsv8_vpw_v5.generation import (  # noqa: F401  (re-exported)
    _parse_candidate_response,
    score_candidates_batch_v5,
)
from prompt_methods.mctsv8_vpw_v5.prompts import V5_DIVERSITY_PROMPT, V5_DIVERSITY_ROLES
from prompt_methods.mctsv8_vpw_v5_code.code_exec import solve_candidates
from prompt_methods.mctsv8_vpw_v5_code.generation import generate_model_candidates


def _retries(cfg):
    return int(getattr(cfg.prompt_method, "candidate_gen_retries", 2))


def generate_normal_candidates(cfg, image_url, model, question, sub_questions, sub_answers, depth, width):
    """`width` model-written candidates (retried when none parse), then the Python solving step."""
    candidates = []
    for _ in range(_retries(cfg) + 1):
        candidates = generate_model_candidates(
            cfg, image_url, model, question, sub_questions, sub_answers, depth, width
        )
        if candidates:
            break
    return solve_candidates(cfg, model, question, sub_questions, sub_answers, candidates, depth)


def generate_diverse_candidates(cfg, image_url, model, question, sub_questions, sub_answers, normal_candidates,
                                depth, count):
    """`count` diverse candidates, one per role in V5_DIVERSITY_ROLES (first `count` roles), retried when empty."""
    history = _format_history(sub_questions, sub_answers)
    candidates_text = _format_candidates([(q, a) for q, a, *_ in normal_candidates])
    messages = [
        generate_message(
            cfg,
            V5_DIVERSITY_PROMPT.format(question=question, history=history, normal_candidates=candidates_text,
                                       role=role, depth=depth),
            image_url, step=depth,
        )
        for role in V5_DIVERSITY_ROLES[:count]
    ]
    result = []
    for _ in range(_retries(cfg) + 1):
        result = []
        for responses in model.get_response_batch(messages, n=1, continue_final_message=False):
            if responses:
                q, a, t = _parse_candidate_response(responses[0], depth)
                if q and a:
                    result.append((q, a, t))
        if result:
            break
    return result
