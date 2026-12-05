"""代码质量过滤器 - 在添加代码候选前进行质量检查"""

def code_quality_filter(code_result, original_answer, sub_question):
    """
    过滤低质量的代码结果

    返回: (should_add: bool, confidence: float, reason: str)
    """

    # 1. 基本检查：代码是否成功执行
    if code_result.get('status') != 'code_answer':
        return False, 0.0, "Code execution failed"

    result = code_result.get('result', '')

    # 2. 结果格式检查
    if not result or result.strip() == '' or result == 'N/A':
        return False, 0.0, "Empty or N/A result"

    # 3. 数值合理性检查
    import re
    numbers = re.findall(r'-?\d+(?:\.\d+)?', result)
    if numbers:
        try:
            numeric_values = [float(n) for n in numbers]
            # 检查是否有异常大或异常小的值
            for val in numeric_values:
                if abs(val) > 1e10:
                    return False, 0.3, f"Suspiciously large value: {val}"
                if 0 < abs(val) < 1e-10:
                    return False, 0.3, f"Suspiciously small value: {val}"
        except:
            pass

    # 4. 一致性检查：代码结果中的数字是否出现在原始推理中
    original_numbers = set(re.findall(r'\b\d+\b', original_answer))
    result_numbers = set(re.findall(r'\b\d+\b', result))

    # 如果有共同数字，说明代码可能是基于推理计算的，更可信
    common_numbers = original_numbers & result_numbers
    consistency_score = len(common_numbers) / max(len(result_numbers), 1)

    # 5. 计算综合置信度
    confidence = 0.5  # 基础分

    # 执行成功加分
    attempts = code_result.get('attempts', 1)
    if attempts == 1:
        confidence += 0.2  # 一次成功，加分
    elif attempts > 3:
        confidence -= 0.2  # 多次重试，减分

    # 一致性加分
    confidence += consistency_score * 0.3

    # 6. 决策阈值
    threshold = 0.6  # 只有置信度 > 0.6 才添加代码候选

    should_add = confidence >= threshold
    reason = f"Confidence: {confidence:.2f}, Attempts: {attempts}, Consistency: {consistency_score:.2f}"

    return should_add, confidence, reason


def solve_candidates_with_filter(cfg, model, question, sub_questions, sub_answers, candidates, depth):
    """
    改进版 solve_candidates，添加质量过滤
    """
    from prompt_methods.mctsv8_vpw_v5_code.code_exec import solve_candidates

    # 调用原始代码执行
    all_candidates = solve_candidates(cfg, model, question, sub_questions, sub_answers, candidates, depth)

    # 分离原始候选和代码候选
    originals = []
    code_candidates = []

    for cand in all_candidates:
        if len(cand) >= 4 and isinstance(cand[3], dict):
            meta = cand[3]
            if meta.get('status') == 'code_answer':
                # 这是代码候选，需要过滤
                q, a, t, meta = cand
                should_add, confidence, reason = code_quality_filter(meta, meta.get('original_answer', ''), q)

                if should_add:
                    # 添加置信度信息
                    meta['code_confidence'] = confidence
                    meta['filter_reason'] = reason
                    code_candidates.append((q, a, t, meta))
                else:
                    print(f"[Code Filter] Rejected code candidate: {reason}")
            else:
                originals.append(cand)
        else:
            originals.append(cand)

    # 只保留高质量代码候选，仍然放在前面
    return code_candidates + originals


# 使用示例
"""
在 generation.py 中替换：

from .improved_code_filter import solve_candidates_with_filter

def generate_normal_candidates(cfg, image_url, model, question, sub_questions, sub_answers, depth, width):
    candidates = []
    for _ in range(_retries(cfg) + 1):
        candidates = generate_model_candidates(...)
        if candidates:
            break
    # 使用带过滤的版本
    return solve_candidates_with_filter(cfg, model, question, sub_questions, sub_answers, candidates, depth)
"""
