#!/usr/bin/env python
"""
统计pass@N指标：MCTS树中是否出现过正确答案
"""
import pickle
import json
import os
import re
from collections import Counter

def extract_answer_from_terminal(node):
    """从terminal节点提取最终答案"""
    if hasattr(node, 'sub_answers') and node.sub_answers:
        last_sub_answer = node.sub_answers[-1]
        if last_sub_answer and 'answer is' in last_sub_answer.lower():
            matches = re.findall(r'answer is\s+([^.\[]+)', last_sub_answer, re.IGNORECASE)
            if matches:
                return matches[-1].strip()
    return None

def extract_number(answer_text):
    """从答案文本中提取数字"""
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

def collect_all_terminal_answers(tree_root, max_depth=15):
    """收集树中所有terminal节点的答案"""
    answers = []

    def recurse(node, depth=0):
        if depth > max_depth:
            return

        if hasattr(node, 'is_terminal') and node.is_terminal:
            answer = extract_answer_from_terminal(node)
            if answer:
                answers.append(answer)
            return

        if hasattr(node, 'children') and node.children:
            for child in node.children:
                recurse(child, depth+1)

    recurse(tree_root)
    return answers

def main():
    output_dir = 'newoutputs/v5.4/amc23/qwen30b_r8'
    tree_dir = os.path.join(output_dir, 'tree_results')
    gen_file = os.path.join(output_dir, 'generation.json')

    with open(gen_file, 'r', encoding='utf-8') as f:
        problems = json.load(f)

    print(f"Total problems: {len(problems)}")
    print("=" * 70)

    pass_at_n_count = 0  # 树中出现过正确答案的题目数
    selected_correct_count = 0  # 最终投票正确的题目数
    total_valid = 0
    details = []

    for problem_id, problem_data in problems.items():
        tree_file = os.path.join(tree_dir, f'{problem_id}.pkl')
        ground_truth = problem_data['answer']

        if not os.path.exists(tree_file):
            print(f"[{problem_id}] Tree file not found")
            continue

        try:
            with open(tree_file, 'rb') as f:
                tree_root = pickle.load(f)

            # 收集所有terminal答案
            terminal_answers = collect_all_terminal_answers(tree_root)

            # 提取所有数字答案
            numeric_answers = []
            for ans in terminal_answers:
                num = extract_number(ans)
                if num is not None:
                    numeric_answers.append(num)

            # 检查是否有正确答案出现
            has_correct_in_tree = False
            correct_count_in_tree = 0
            if ground_truth is not None and numeric_answers:
                correct_in_tree = [a for a in numeric_answers if abs(a - ground_truth) < 1e-5]
                has_correct_in_tree = len(correct_in_tree) > 0
                correct_count_in_tree = len(correct_in_tree)

            # 最终投票（使用Counter）
            if numeric_answers:
                vote_counts = Counter(numeric_answers)
                final_answer = vote_counts.most_common(1)[0][0]
                is_final_correct = abs(final_answer - ground_truth) < 1e-5 if ground_truth is not None else False
            else:
                final_answer = None
                is_final_correct = False

            if has_correct_in_tree:
                pass_at_n_count += 1
            if is_final_correct:
                selected_correct_count += 1
            if final_answer is not None:
                total_valid += 1

            status_tree = "PASS" if has_correct_in_tree else "FAIL"
            status_final = "CORRECT" if is_final_correct else "WRONG"

            print(f"[{problem_id}] Tree:{status_tree} (correct in {correct_count_in_tree}/{len(numeric_answers)}) | "
                  f"Final:{status_final} pred={final_answer}, gold={ground_truth}")

            details.append({
                'id': int(problem_id),
                'ground_truth': ground_truth,
                'has_correct_in_tree': has_correct_in_tree,
                'correct_count_in_tree': correct_count_in_tree,
                'total_terminal_answers': len(numeric_answers),
                'final_answer': final_answer,
                'final_correct': is_final_correct,
                'oracle_gap': has_correct_in_tree and not is_final_correct
            })

        except Exception as e:
            print(f"[{problem_id}] Error: {e}")

    # 统计
    accuracy = selected_correct_count / total_valid if total_valid > 0 else 0
    pass_at_n_accuracy = pass_at_n_count / len(details) if details else 0
    oracle_gap = sum(1 for d in details if d['oracle_gap'])

    print("=" * 70)
    print(f"Total problems processed: {len(details)}")
    print(f"Valid predictions: {total_valid}")
    print()
    print(f"**Pass@N (correct answer appeared in tree): {pass_at_n_count}/{len(details)} = {100*pass_at_n_accuracy:.2f}%**")
    print(f"**Final accuracy (voting): {selected_correct_count}/{total_valid} = {100*accuracy:.2f}%**")
    print()
    print(f"Oracle gap (correct in tree but not selected): {oracle_gap} problems")
    print("=" * 70)

    # 保存详细结果
    output_file = os.path.join(output_dir, 'pass_at_n_analysis.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'total_problems': len(details),
            'valid_predictions': total_valid,
            'pass_at_n_count': pass_at_n_count,
            'pass_at_n_accuracy': pass_at_n_accuracy,
            'selected_correct_count': selected_correct_count,
            'final_accuracy': accuracy,
            'oracle_gap_count': oracle_gap,
            'details': details
        }, f, indent=2, ensure_ascii=False)

    print(f"Details saved to: {output_file}")

if __name__ == "__main__":
    main()
