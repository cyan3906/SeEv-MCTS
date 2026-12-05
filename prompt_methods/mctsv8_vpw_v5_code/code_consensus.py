"""多次代码生成 + 一致性验证 - 提高可靠性"""

def generate_code_with_consensus(cfg, model, question, history, sub_question, n_versions=3):
    """
    生成多个代码版本，只有结果一致时才采纳

    Args:
        n_versions: 生成的代码版本数（建议 3-5）

    Returns:
        result, confidence, all_results
    """
    from collections import Counter

    all_results = []
    all_codes = []

    # 生成多个版本
    for i in range(n_versions):
        # 添加随机性提示，让每次生成略有不同
        prompt_variation = f"\n(Approach {i+1}: Try a different computational strategy if possible)"

        response = model.generate(prompt + prompt_variation)
        code = extract_code(response)

        if code:
            result, error = execute_code(code)
            if result:
                all_results.append(normalize_result(result))
                all_codes.append(code)

    if not all_results:
        return None, 0.0, []

    # 统计结果一致性
    result_counts = Counter(all_results)
    most_common_result, count = result_counts.most_common(1)[0]

    # 计算置信度
    confidence = count / len(all_results)

    # 一致性阈值：至少 2/3 的结果相同
    consensus_threshold = 0.67

    if confidence >= consensus_threshold:
        # 找到生成该结果的最简洁的代码
        best_code = min(
            [code for code, res in zip(all_codes, all_results) if res == most_common_result],
            key=lambda c: len(c)
        )
        return {
            'result': most_common_result,
            'confidence': confidence,
            'consensus': f"{count}/{len(all_results)} agree",
            'code': best_code,
            'all_results': all_results
        }, confidence, all_results
    else:
        # 结果不一致，拒绝使用代码
        return None, confidence, all_results


def normalize_result(result_string):
    """标准化结果以便比较"""
    import re
    # 提取所有数字
    numbers = re.findall(r'-?\d+(?:\.\d+)?(?:/\d+)?', result_string)
    # 转换为标准形式
    normalized = []
    for num in numbers:
        if '/' in num:
            # 分数形式
            parts = num.split('/')
            normalized.append(f"{int(parts[0])}/{int(parts[1])}")
        else:
            # 小数形式，保留4位
            normalized.append(f"{float(num):.4f}")
    return tuple(normalized)
