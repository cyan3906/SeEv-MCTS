#!/usr/bin/env python
"""
分析不同rollout次数下的pass@N指标
即：MCTS树中是否出现过正确答案
"""
import json
import os
import re
from collections import Counter

def extract_number(answer_text):
    if not answer_text:
        return None
    try:
        return float(answer_text)
    except:
        pass
    numbers = re.findall(r'-?\d+\.?\d*', answer_text)
    if numbers:
        try:
            return float(numbers[-1])
        except:
            return None
    return None

def extract_final_answer_from_path(path):
    """从rollout路径中提取最终答案"""
    if not path:
        return None
    terminal_node = path[-1]
    sub_answer = terminal_node.get('sub_answer', '')
    if sub_answer and 'answer is' in sub_answer.lower():
        matches = re.findall(r'answer is\s+([^.\[]+)', sub_answer, re.IGNORECASE)
        if matches:
            return matches[-1].strip()
    return None

def analyze_pass_at_n_by_rollout(output_dir, max_rollout):
    """分析最多使用max_rollout次rollout时有多少题目出现过正确答案"""
    tree_dir = os.path.join(output_dir, 'tree_results')
    gen_file = os.path.join(output_dir, 'generation.json')

    with open(gen_file, 'r', encoding='utf-8') as f:
        problems = json.load(f)

    pass_at_n_count = 0  # 出现过正确答案的题目数
    total = 0
    selected_correct = 0  # 最终选中正确答案的题目数

    for problem_id, problem_data in problems.items():
        trace_file = os.path.join(tree_dir, f'{problem_id}.trace.jsonl')
        if not os.path.exists(trace_file):
            continue

        ground_truth = problem_data['answer']
        if ground_truth is None:
            continue

        terminal_answers = []

        try:
            with open(trace_file, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    if line_num > max_rollout:
                        break
                    try:
                        rollout_data = json.loads(line)
                        path = rollout_data.get('path', [])
                        answer_text = extract_final_answer_from_path(path)
                        if answer_text:
                            terminal_answers.append(answer_text)
                    except json.JSONDecodeError:
                        continue

            if not terminal_answers:
                continue

            # 转换为数字
            numeric_answers = []
            for ans in terminal_answers:
                num = extract_number(ans)
                if num is not None:
                    numeric_answers.append(num)

            if not numeric_answers:
                continue

            total += 1

            # 检查是否有正确答案出现
            has_correct = any(abs(ans - ground_truth) < 1e-5 for ans in numeric_answers)
            if has_correct:
                pass_at_n_count += 1

            # 检查投票结果是否正确
            vote_counts = Counter(numeric_answers)
            final_answer = vote_counts.most_common(1)[0][0]
            if abs(final_answer - ground_truth) < 1e-5:
                selected_correct += 1

        except Exception as e:
            continue

    pass_at_n_rate = pass_at_n_count / total if total > 0 else 0
    accuracy = selected_correct / total if total > 0 else 0

    return pass_at_n_count, selected_correct, total, pass_at_n_rate, accuracy

def main():
    output_dir = 'newoutputs/v5.4/amc23/qwen30b_r8'

    print("=" * 70)
    print("V5.4 Pass@N 指标随Rollout次数变化分析")
    print("=" * 70)
    print()

    results = []
    for rollout in range(1, 9):
        pass_n, correct, total, pass_rate, acc = analyze_pass_at_n_by_rollout(output_dir, rollout)
        results.append({
            'rollout': rollout,
            'pass_at_n': pass_n,
            'selected_correct': correct,
            'total': total,
            'pass_at_n_rate': pass_rate,
            'accuracy': acc,
            'oracle_gap': pass_n - correct
        })
        print(f"r={rollout}: Pass@N={pass_n}/{total} ({100*pass_rate:.1f}%) | "
              f"Selected={correct}/{total} ({100*acc:.1f}%) | "
              f"Gap={pass_n - correct}")

    print()
    print("=" * 70)
    print("关键指标:")
    print()
    print(f"  最终 r=8:")
    print(f"    - 正确答案出现数: {results[-1]['pass_at_n']}/{results[-1]['total']} ({100*results[-1]['pass_at_n_rate']:.1f}%)")
    print(f"    - 最终选中正确数: {results[-1]['selected_correct']}/{results[-1]['total']} ({100*results[-1]['accuracy']:.1f}%)")
    print(f"    - Oracle Gap: {results[-1]['oracle_gap']} 题")
    print()
    print("=" * 70)

    # 保存结果
    output_file = os.path.join(output_dir, 'pass_at_n_by_rollout.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    print(f"\n结果已保存到: {output_file}")

if __name__ == "__main__":
    main()
