import json
import os
from collections import defaultdict
import re

# 定义目录路径
directories = {
    "aime2026_litesearch_qwen30b_20k": r"D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\newoutputs\aime2026_litesearch_qwen30b_20k",
    "aime2026_vpw_v5_2_r10_qwen3_30b": r"D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\newoutputs\aime2026_vpw_v5_2_r10_qwen3_30b",
    "aime2026_vpw_v5_5_qwen30b_r6_backup": r"D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\newoutputs\aime2026_vpw_v5_5_qwen30b_r6_backup",
    "aime2026_mctsv8_a_qwen30b_r6": r"D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\newoutputs\aime2026_mctsv8_a_qwen30b_r6"
}

def extract_answer_from_text(text):
    """从文本中提取答案（数字）"""
    # 尝试多种模式提取答案
    patterns = [
        r'(?:answer is|Answer:|final answer is)\s*[:\s]*(\d+)',
        r'(?:The answer is|answer:)\s*[:\s]*(\d+)',
        r'\b(\d+)\b'  # 任何独立的数字
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1]  # 返回最后一个匹配
    return None

def check_coverage_from_evaluation_enhanced(eval_file):
    """从evaluation_enhanced.json读取覆盖率（AIME2026_bgmcts_20k格式）"""
    coverage_data = {}

    if not os.path.exists(eval_file):
        return coverage_data

    with open(eval_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for result in data.get('results', []):
        problem_id = result['task_id']
        gold = result['gold']
        covered = result.get('gold_in_tree', False)

        # 获取预测答案 - 从top_k_results中的k=1
        pred = None
        if 'top_k_results' in result and '1' in result['top_k_results']:
            pred = result['top_k_results']['1'].get('predicted')

        correct = (pred == gold) if pred is not None else False

        coverage_data[problem_id] = {
            'covered': covered,
            'correct': correct,
            'gold': str(gold),
            'pred': str(pred) if pred is not None else 'N/A'
        }

    return coverage_data

def check_coverage_from_results_jsonl(results_file):
    """从results.jsonl读取覆盖率（其他格式）"""
    coverage_data = {}

    if not os.path.exists(results_file):
        return coverage_data

    with open(results_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  警告: 第{line_num}行JSON解析错误，跳过")
                continue

            problem_id = data['id']
            gold_answer = str(data['gold']).strip()

            # 检查是否在terminal_answers中出现过正确答案
            covered = False
            terminal_answers = data.get('terminal_answers', [])

            for answer_text in terminal_answers:
                # 直接检查gold答案是否在文本中
                if gold_answer in str(answer_text):
                    covered = True
                    break

                # 也尝试提取数字进行比较
                extracted = extract_answer_from_text(str(answer_text))
                if extracted == gold_answer:
                    covered = True
                    break

            coverage_data[problem_id] = {
                'covered': covered,
                'correct': data.get('correct', False),
                'gold': gold_answer,
                'pred': str(data.get('pred', 'N/A'))
            }

    return coverage_data

def check_coverage(directory_path):
    """检查一个目录的覆盖率，自动识别格式"""
    # 优先检查evaluation_enhanced.json
    eval_file = os.path.join(directory_path, 'evaluation_enhanced.json')
    if os.path.exists(eval_file):
        return check_coverage_from_evaluation_enhanced(eval_file)

    # 否则检查results.jsonl
    results_file = os.path.join(directory_path, 'results.jsonl')
    if os.path.exists(results_file):
        return check_coverage_from_results_jsonl(results_file)

    return {}

# 分析每个目录
all_results = {}
for name, path in directories.items():
    print(f"\n分析目录: {name}")
    print(f"目录路径: {path}")

    coverage_data = check_coverage(path)
    all_results[name] = coverage_data

    if coverage_data:
        total_problems = len(coverage_data)
        covered_count = sum(1 for v in coverage_data.values() if v['covered'])
        correct_count = sum(1 for v in coverage_data.values() if v['correct'])

        coverage_rate = covered_count / total_problems * 100
        accuracy = correct_count / total_problems * 100

        print(f"  总题目数: {total_problems}")
        print(f"  覆盖数（推理中出现正确答案）: {covered_count}")
        print(f"  覆盖率: {coverage_rate:.2f}%")
        print(f"  最终正确数: {correct_count}")
        print(f"  最终准确率: {accuracy:.2f}%")
        print(f"  覆盖但未选中: {covered_count - correct_count}")
    else:
        print(f"  数据文件不存在或为空")

# 统计所有方法的并集覆盖情况
print("\n" + "="*80)
print("跨方法统计分析")
print("="*80)

# 获取所有问题ID
all_problem_ids = set()
for results in all_results.values():
    all_problem_ids.update(results.keys())

if all_problem_ids:
    print(f"\n所有问题ID总数: {len(all_problem_ids)}")

    # 统计每个问题被多少个方法覆盖
    problem_coverage_count = defaultdict(int)
    for problem_id in all_problem_ids:
        for name, results in all_results.items():
            if problem_id in results and results[problem_id]['covered']:
                problem_coverage_count[problem_id] += 1

    # 至少被一个方法覆盖的问题数
    union_covered = sum(1 for count in problem_coverage_count.values() if count > 0)
    union_coverage_rate = union_covered / len(all_problem_ids) * 100

    print(f"\n并集覆盖:")
    print(f"  至少被一个方法覆盖的问题数: {union_covered}")
    print(f"  并集覆盖率: {union_coverage_rate:.2f}%")

    # 被所有方法都覆盖的问题数
    num_methods = len([r for r in all_results.values() if r])
    intersection_covered = sum(1 for count in problem_coverage_count.values() if count == num_methods)

    print(f"\n交集覆盖:")
    print(f"  被所有{num_methods}个方法都覆盖的问题数: {intersection_covered}")

    # 覆盖分布
    print(f"\n覆盖分布:")
    for i in range(num_methods + 1):
        count = sum(1 for c in problem_coverage_count.values() if c == i)
        if count > 0:
            print(f"  被{i}个方法覆盖: {count} 题")

    # 找出未被任何方法覆盖的问题
    uncovered_problems = [pid for pid in all_problem_ids if problem_coverage_count[pid] == 0]
    if uncovered_problems:
        print(f"\n未被任何方法覆盖的问题ID: {sorted(uncovered_problems)}")

print("\n分析完成！")
