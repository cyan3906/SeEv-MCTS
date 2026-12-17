#!/usr/bin/env python
"""
分析不同rollout次数下的准确率
通过读取trace.jsonl中每次rollout的历史记录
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
    """从rollout路径中提取最终答案（最后一个节点的答案）"""
    if not path:
        return None

    # 找到最深的节点（terminal节点）
    terminal_node = path[-1]
    sub_answer = terminal_node.get('sub_answer', '')

    if sub_answer and 'answer is' in sub_answer.lower():
        matches = re.findall(r'answer is\s+([^.\[]+)', sub_answer, re.IGNORECASE)
        if matches:
            return matches[-1].strip()

    return None

def analyze_rollout_accuracy(output_dir, max_rollout):
    """分析最多使用max_rollout次rollout时的准确率"""
    tree_dir = os.path.join(output_dir, 'tree_results')
    gen_file = os.path.join(output_dir, 'generation.json')

    with open(gen_file, 'r', encoding='utf-8') as f:
        problems = json.load(f)

    correct = 0
    total = 0

    for problem_id, problem_data in problems.items():
        trace_file = os.path.join(tree_dir, f'{problem_id}.trace.jsonl')

        if not os.path.exists(trace_file):
            continue

        # 读取trace文件，收集前max_rollout次rollout的答案
        terminal_answers = []

        try:
            with open(trace_file, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    if line_num > max_rollout:
                        break

                    try:
                        rollout_data = json.loads(line)
                        path = rollout_data.get('path', [])

                        # 提取这次rollout的最终答案
                        answer_text = extract_final_answer_from_path(path)
                        if answer_text:
                            terminal_answers.append(answer_text)

                    except json.JSONDecodeError:
                        continue

            # 转换为数字并投票
            if not terminal_answers:
                continue

            numeric_answers = []
            for ans in terminal_answers:
                num = extract_number(ans)
                if num is not None:
                    numeric_answers.append(num)

            if numeric_answers:
                vote_counts = Counter(numeric_answers)
                final_answer = vote_counts.most_common(1)[0][0]
                ground_truth = problem_data['answer']

                if ground_truth is not None:
                    is_correct = abs(final_answer - ground_truth) < 1e-5
                    total += 1
                    if is_correct:
                        correct += 1

        except Exception as e:
            continue

    accuracy = correct / total if total > 0 else 0
    return correct, total, accuracy

def main():
    output_dir = 'newoutputs/v5.4/amc23/qwen30b_r8'

    print("=" * 70)
    print("V5.4 准确率随Rollout次数变化分析")
    print("=" * 70)
    print()

    results = []
    for rollout in range(1, 9):
        correct, total, accuracy = analyze_rollout_accuracy(output_dir, rollout)
        results.append({
            'rollout': rollout,
            'correct': correct,
            'total': total,
            'accuracy': accuracy
        })
        print(f"Rollout r={rollout}: {correct}/{total} = {100*accuracy:.2f}%")

    print()
    print("=" * 70)
    print("关键观察:")
    print()

    # 找出提升最大的阶段
    for i in range(1, len(results)):
        prev_acc = results[i-1]['accuracy']
        curr_acc = results[i]['accuracy']
        improvement = curr_acc - prev_acc
        if improvement != 0:
            print(f"  r={results[i-1]['rollout']} → r={results[i]['rollout']}: "
                  f"{improvement:+.2%} 提升")

    print()
    print(f"最终 r=8: {results[-1]['accuracy']:.2%}")
    print("=" * 70)

    # 保存结果
    output_file = os.path.join(output_dir, 'rollout_accuracy_analysis.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    print(f"\n结果已保存到: {output_file}")

if __name__ == "__main__":
    main()
