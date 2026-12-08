import json
import re

# 读取generation.json
with open(r"D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\newoutputs\aime2026_vpw_v5_6_qwen30b_r6\generation.json", 'r', encoding='utf-8') as f:
    data = json.load(f)

def is_numeric_answer(answer):
    """判断答案是否为纯数字型（包括整数、小数、分数等数学表达式）"""
    if answer is None:
        return False

    answer_str = str(answer).strip()

    # 空字符串
    if not answer_str:
        return False

    # 包含变量赋值（如 d=252/25）
    if '=' in answer_str and not answer_str.startswith('$'):
        return False

    # 包含Python代码关键字
    if any(keyword in answer_str.lower() for keyword in ['computed with python', 'python:', 'def ', 'import ']):
        return False

    # 包含[Type A]等标记
    if '[Type' in answer_str or 'Type A' in answer_str:
        return False

    # 尝试判断是否是纯数学表达式
    # 移除LaTeX符号后检查
    cleaned = answer_str.replace('$', '').replace('\\', '').replace('{', '').replace('}', '').strip()
    cleaned = re.sub(r'\[.*?\]', '', cleaned)  # 移除方括号内容
    cleaned = cleaned.strip()

    # 如果清理后是空的
    if not cleaned:
        return False

    # 检查是否只包含数字、运算符、空格、分数斜杠、括号
    if re.match(r'^[\d\s\+\-\*/\(\)\.,frac]+$', cleaned):
        return True

    # 纯数字
    try:
        float(cleaned.replace(',', ''))
        return True
    except:
        pass

    return False

# 统计信息
total_problems = 0
total_subanswers = 0
non_numeric_subanswers = 0
problems_with_non_numeric = 0
null_subanswers = 0

problem_details = []

for problem_id, problem_data in data.items():
    total_problems += 1

    # 获取子答案
    sub_answers = []
    if 'decision' in problem_data and 'memory' in problem_data['decision']:
        memory = problem_data['decision']['memory']
        if 'max_vote_terminal' in memory and 'sub_answers' in memory['max_vote_terminal']:
            sub_answers = memory['max_vote_terminal']['sub_answers']

    num_subanswers = len(sub_answers)
    total_subanswers += num_subanswers

    non_numeric_count = 0
    null_count = 0
    non_numeric_examples = []

    for idx, answer in enumerate(sub_answers):
        if answer is None:
            null_count += 1
            non_numeric_count += 1
            non_numeric_subanswers += 1
            null_subanswers += 1
            non_numeric_examples.append(f"[{idx}] None")
        elif not is_numeric_answer(answer):
            non_numeric_count += 1
            non_numeric_subanswers += 1
            # 保存前100个字符作为示例
            answer_preview = str(answer)[:100] if len(str(answer)) > 100 else str(answer)
            non_numeric_examples.append(f"[{idx}] {answer_preview}")

    if non_numeric_count > 0:
        problems_with_non_numeric += 1
        problem_details.append({
            'id': problem_id,
            'total_subanswers': num_subanswers,
            'non_numeric_count': non_numeric_count,
            'null_count': null_count,
            'examples': non_numeric_examples[:3]  # 只保存前3个示例
        })

# 输出统计结果
print("=" * 80)
print("子答案分析报告")
print("=" * 80)
print(f"\n总题目数: {total_problems}")
print(f"总子答案数: {total_subanswers}")
print(f"非数字型子答案数: {non_numeric_subanswers}")
print(f"其中null答案数: {null_subanswers}")
print(f"非数字型答案占比: {non_numeric_subanswers/total_subanswers*100:.2f}%")
print(f"\n包含非数字型子答案的题目数: {problems_with_non_numeric}")
print(f"包含非数字型子答案的题目占比: {problems_with_non_numeric/total_problems*100:.2f}%")

print(f"\n平均每题子答案数: {total_subanswers/total_problems:.2f}")
print(f"平均每题非数字型子答案数: {non_numeric_subanswers/total_problems:.2f}")

# 输出每个题目的详细情况
print("\n" + "=" * 80)
print("各题目详细情况（前20个包含非数字型答案的题目）")
print("=" * 80)

for detail in problem_details[:20]:
    print(f"\n题目ID: {detail['id']}")
    print(f"  总子答案数: {detail['total_subanswers']}")
    print(f"  非数字型: {detail['non_numeric_count']} ({detail['non_numeric_count']/detail['total_subanswers']*100:.1f}%)")
    print(f"  null答案: {detail['null_count']}")
    if detail['examples']:
        print(f"  示例:")
        for example in detail['examples']:
            print(f"    {example}")

# 统计类型分布
print("\n" + "=" * 80)
print("非数字型答案类型分布（样本分析）")
print("=" * 80)

type_counts = {
    'null': 0,
    'with_variable_assignment': 0,  # 如 d=252/25
    'with_python_keyword': 0,
    'with_type_marker': 0,  # 如 [Type A]
    'other': 0
}

for problem_id, problem_data in data.items():
    sub_answers = []
    if 'decision' in problem_data and 'memory' in problem_data['decision']:
        memory = problem_data['decision']['memory']
        if 'max_vote_terminal' in memory and 'sub_answers' in memory['max_vote_terminal']:
            sub_answers = memory['max_vote_terminal']['sub_answers']

    for answer in sub_answers:
        if answer is None:
            type_counts['null'] += 1
        elif not is_numeric_answer(answer):
            answer_str = str(answer)
            if '=' in answer_str and not answer_str.startswith('$'):
                type_counts['with_variable_assignment'] += 1
            elif 'python' in answer_str.lower() or 'computed' in answer_str.lower():
                type_counts['with_python_keyword'] += 1
            elif '[Type' in answer_str or 'Type A' in answer_str:
                type_counts['with_type_marker'] += 1
            else:
                type_counts['other'] += 1

for type_name, count in type_counts.items():
    print(f"{type_name}: {count} ({count/non_numeric_subanswers*100:.1f}%)")
