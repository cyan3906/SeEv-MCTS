"""v5.1 candidate generation - Qwen30B adapted version.

Differences from v5_2:
  * Uses Qwen30B-specific prompts with explicit format requirements
  * Uses Qwen30B-specific parsing (more flexible for Qwen30B's output style)
  * Adapted for Qwen30B's output style
"""
from prompt_methods.mctsv8_vpw.generation import _format_candidates, _format_history
from prompt_methods.mctsv8.utils_call import generate_message
from prompt_methods.mctsv8_vpw_v5.generation import generate_diverse_candidates
# Reward scorer with the reward_with_reason switch (default True = original behaviour)
from prompt_methods.mctsv8_vpw_v5_2_qwen30b.reward_switch import score_candidates_batch_v5
from prompt_methods.mctsv8_vpw_v5.prompts import V5_DIVERSITY_PROMPT, V5_DIVERSITY_ROLES
# Import from generation_full which uses local prompts and parsing
from prompt_methods.mctsv8_vpw_v5_2_qwen30b.generation_full import generate_normal_candidates, solve_candidates, generate_model_candidates
# Use Qwen30B-specific parsing instead of the shared one
from prompt_methods.mctsv8_vpw_v5_2_qwen30b.parsing_qwen30b import _parse_candidate_response_qwen30b as _parse_candidate_response

# Re-export all functions that node.py needs
__all__ = ['generate_normal_candidates', 'generate_diverse_candidates', 'score_candidates_batch_v5', '_parse_candidate_response']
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
