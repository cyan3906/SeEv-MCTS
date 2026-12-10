"""v5.7.4 candidate generation: Integration of v5.7.2 (B-type handling) + v5.7.3 (geometry pipeline).

v5.7.4 integrated features:
  From v5.7.2:
    - B-type (symbolic algebra) sub-questions with sympy support
    - Self-verification via CHECK: PASS/FAIL mechanism for B-type
    - Configurable retry counts per solver type
    - Symbolic results (expressions/equations) accepted for B-type

  From v5.7.3:
    - Type C (geometry/spatial) problems with three-stage pipeline
    - Condition list extraction with ambiguity detection
    - Modeling fork (coordinate/trig/synthetic approaches)
    - Back-substitution verification

v5.7 base improvements over v5.6:
1. Enhanced code execution prompts that emphasize directly answering sub-questions
2. Result validation: checks if code output actually answers the sub-question
3. Smart retry mechanism with detailed feedback when results don't match expectations
4. Max 1 retry (2 total attempts) before falling back to original model answer

Retained from v5.6:
1. Deterministic terminal generation (from v5.3)
2. Verified candidates scoring boost (*1.02) [Modified from 1.08 in v5.4]
3. Code quality filtering (threshold=0.4) [Modified from 0.6 in v5.4]
4. Format conversion for code-verified answers [From v5.4]

Key parameters:
- Verified boost: 1.02x (conservative)
- Code quality threshold: 0.4 (lenient, retain more candidates)
- Max code retries: 1 (v5.7: reduced from 3), configurable per type in v5.7.2+
"""

import re
import threading
from prompt_methods.mctsv8.prompts import (
    answer_prefix,
    overall_question_prefix,
    plan_prompt,
    question_prefix,
    subquestion_prefix,
)
from prompt_methods.mctsv8.utils_call import generate_message
from .code_exec import solve_candidates  # v5.7: Use local code_exec with improved prompts
from .geometry import geometry_setup_candidates  # v5.7.3: condition list + modeling fork for Type C
from prompt_methods.mctsv8_vpw_v5_code.generation import generate_model_candidates
from prompt_methods.mctsv8_vpw_v5_2 import generation as _v52

# Import format converter for code-verified answers
try:
    from .format_converter import MathFormatConverter
    _format_converter = MathFormatConverter()
    _has_converter = True
except ImportError:
    print("[Warning] Format converter not available, code answers will keep Python format")
    _has_converter = False

_parse_candidate_response = _v52._parse_candidate_response
generate_diverse_candidates = _v52.generate_diverse_candidates


# ============================================================================
# v5.5 Feature 1: Code Quality Filter (threshold adjusted to 0.4)
# ============================================================================

def code_quality_filter(code_meta, original_answer):
    """
    Filter low-quality code candidates

    Returns: (should_keep: bool, confidence: float, reason: str)
    """
    if code_meta.get('status') != 'code_answer':
        return True, 1.0, "Not a code candidate"  # 保留非代码候选

    # 基础置信度
    confidence = 0.5

    # 执行尝试次数
    attempts = code_meta.get('attempts', 1)
    if attempts == 1:
        confidence += 0.2  # 一次成功，高质量
    elif attempts > 3:
        confidence -= 0.2  # 多次重试，低质量

    # 结果合理性检查
    result = code_meta.get('result', '')
    numbers = re.findall(r'-?\d+(?:\.\d+)?', str(result))
    if numbers:
        try:
            numeric_values = [float(n) for n in numbers]
            for val in numeric_values:
                if abs(val) > 1e10:
                    confidence -= 0.3
                    reason = f"Suspicious large value: {val}"
                    break
                if 0 < abs(val) < 1e-10:
                    confidence -= 0.3
                    reason = f"Suspicious small value: {val}"
                    break
        except:
            pass

    # 🔥 v5.5 修改: 决策阈值从 0.6 降低到 0.4 (更宽松的过滤)
    threshold = 0.4
    should_keep = confidence >= threshold

    if not should_keep:
        reason = f"Low confidence: {confidence:.2f} (attempts={attempts})"
    else:
        reason = f"Good confidence: {confidence:.2f}"

    return should_keep, confidence, reason


# ============================================================================
# v5.5 Feature 2: Verified Candidates Scoring Boost (adjusted to 1.02)
# ============================================================================

def score_candidates_batch_v5(cfg, image_url, model, question, sub_questions, sub_answers, candidates):
    """
    v5.5: Score candidates with adjusted verified boost

    When code execution result matches the original answer (verified),
    boost the reward by 1.02x (modified from 1.08x in v5.4)
    """
    # 🔥 v5.5 修改: 获取配置中的boost值，默认从 1.08 改为 1.02
    verified_boost_multiplier = getattr(cfg.prompt_method, 'verified_boost_multiplier', 1.02)

    # 获取基础评分
    base_rewards = _v52.score_candidates_batch_v5(
        cfg, image_url, model, question, sub_questions, sub_answers, candidates
    )

    # 应用 verified 增强
    enhanced_rewards = []
    for cand, reward in zip(candidates, base_rewards):
        if len(cand) >= 4 and isinstance(cand[3], dict):
            meta = cand[3]

            # 🔥 核心：Verified 候选获得 1.02x 评分加成 (Modified from 1.08x)
            if meta.get('status') in ('verified', 'geom_verified'):
                base_score = reward['sub_answer_reward']
                boosted_score = min(base_score * verified_boost_multiplier, 1.0)  # 上限 1.0

                reward['sub_answer_reward'] = boosted_score
                reward['base_sub_answer_reward'] = base_score
                reward['verified_boost'] = True
                reward['boost_amount'] = boosted_score - base_score

                print(f"[v5.5 Verified Boost {verified_boost_multiplier}x] {base_score:.3f} → {boosted_score:.3f} (+{boosted_score - base_score:.3f})")

        enhanced_rewards.append(reward)

    return enhanced_rewards


# ============================================================================
# Helper Functions
# ============================================================================

def _retries(cfg):
    return int(getattr(cfg.prompt_method, "candidate_gen_retries", 2))


def _convert_code_format_to_math(candidates):
    """
    Convert Python code format answers to mathematical format

    Args:
        candidates: List of (question, answer, type, meta) tuples

    Returns:
        List of candidates with converted answers
    """
    if not _has_converter:
        return candidates

    converted_candidates = []
    conversion_count = 0

    for cand in candidates:
        if len(cand) >= 4 and isinstance(cand[3], dict):
            question, answer, cand_type, meta = cand[0], cand[1], cand[2], cand[3]

            # Only convert code-verified answers
            if meta.get('status') in ['code_answer', 'verified']:
                original_answer = str(answer)

                # Apply format conversion
                converted_answer = _format_converter.convert(original_answer)

                # Only update if conversion actually changed something
                if converted_answer != original_answer:
                    conversion_count += 1
                    # Store original for debugging
                    meta['original_code_format'] = original_answer
                    meta['format_converted'] = True

                    print(f"[v5.5 Format Conversion]")
                    print(f"  Original: {original_answer[:80]}")
                    print(f"  Converted: {converted_answer[:80]}")

                    # Return converted candidate
                    converted_candidates.append((question, converted_answer, cand_type, meta))
                else:
                    # No change needed
                    converted_candidates.append(cand)
            else:
                # Not a code answer, keep as-is
                converted_candidates.append(cand)
        else:
            # Malformed candidate, keep as-is
            converted_candidates.append(cand)

    if conversion_count > 0:
        print(f"[v5.5 Format Conversion] Converted {conversion_count}/{len(candidates)} code answers to math format")

    return converted_candidates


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
                temperature=0.1,  # v5.3 feature: low temperature for deterministic generation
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


def _geometry_lock(model):
    lock = getattr(model, "_v573_lock", None)
    if lock is None:
        lock = threading.Lock()
        setattr(model, "_v573_lock", lock)
    return lock


def _prepend_geometry_setup(cfg, model, question, sub_questions, candidates):
    """v5.7.3: on the first step of a Type C problem, prepend the modeling-setup candidates.

    They go first for the same reason code candidates do: an unvisited child scores +inf and `max`
    keeps the first, so a verified construction is explored before the model's own decomposition.
    The lock serializes the cached condition list: problems run in parallel share one model.
    """
    if sub_questions or not getattr(cfg.prompt_method, "geom_pipeline_enabled", False):
        return candidates
    if not any(len(c) >= 3 and str(c[2]).upper() == "C" for c in candidates):
        return candidates
    root = getattr(model, "_v573_root", None)
    if root is None:
        return candidates
    try:
        with _geometry_lock(model):
            setup = geometry_setup_candidates(cfg, model, question, root)
    except Exception as exc:  # the geometry pipeline must never break the search
        print(f"[v5.7.3 geometry] setup failed: {type(exc).__name__}: {exc}")
        return candidates
    return setup + candidates if setup else candidates


def generate_normal_candidates(cfg, image_url, model, question, sub_questions, sub_answers, depth, width):
    """
    v5.7.3: v5.7.1 generation plus the Type C geometry pipeline.

    Flow:
    1. Generate model candidates (or use deterministic terminal generation)
    2. v5.7.3: if any candidate is Type C, prepend condition-list / modeling-setup candidates
    3. Execute code validation via solve_candidates
    4. Convert code format to math format
    5. Filter low-quality code candidates
    """
    # For non-terminal steps, use v5.2's generation
    if depth != cfg.prompt_method.decompose_question_num:
        candidates = []
        for _ in range(_retries(cfg) + 1):
            candidates = generate_model_candidates(
                cfg, image_url, model, question, sub_questions, sub_answers, depth, width
            )
            if candidates:
                break
        candidates = _prepend_geometry_setup(cfg, model, question, sub_questions, candidates)
        all_candidates = solve_candidates(cfg, model, question, sub_questions, sub_answers, candidates, depth)
        # 🔥 Convert Python code format to math format
        all_candidates = _convert_code_format_to_math(all_candidates)
    else:
        # For terminal step, use v5.3's low-temperature generation
        candidates = []
        for _ in range(_retries(cfg) + 1):
            candidates = _terminal_model_candidates(
                cfg, image_url, model, question, sub_questions, sub_answers, depth
            )
            if candidates:
                break
        all_candidates = solve_candidates(cfg, model, question, sub_questions, sub_answers, candidates, depth)
        # 🔥 Convert Python code format to math format
        all_candidates = _convert_code_format_to_math(all_candidates)

    # 🔥 v5.5 Feature: Apply code quality filter (threshold=0.4)
    filtered_candidates = []
    code_filtered_count = 0

    for cand in all_candidates:
        if len(cand) >= 4 and isinstance(cand[3], dict):
            meta = cand[3]

            # 检查是否是代码候选
            if meta.get('status') in ('code_answer', 'geom_verified'):
                should_keep, confidence, reason = code_quality_filter(meta, meta.get('original_answer', ''))

                if should_keep:
                    # 添加置信度信息
                    meta['code_confidence'] = confidence
                    meta['filter_reason'] = reason
                    filtered_candidates.append(cand)
                else:
                    code_filtered_count += 1
                    print(f"[v5.5 Code Filter] Rejected: {reason}")
            else:
                # 非代码候选（verified, 或原始候选）直接保留
                filtered_candidates.append(cand)
        else:
            # 保留其他候选
            filtered_candidates.append(cand)

    if code_filtered_count > 0:
        print(f"[v5.5 Code Filter] Filtered {code_filtered_count}/{len(all_candidates)} low-quality code candidates")

    return filtered_candidates
