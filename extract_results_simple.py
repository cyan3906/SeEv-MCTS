#!/usr/bin/env python
"""
简单的结果提取脚本：从MCTS树中提取最终答案
"""
import pickle
import json
import os
from collections import Counter

def extract_answer_from_tree(tree_root):
    """从MCTS树根节点提取最终答案（通过terminal节点投票）"""

    # 收集所有terminal节点的答案
    terminal_answers = []

    def collect_terminal_answers(node, depth=0, max_depth=15):
        """递归收集terminal节点答案"""
        if depth > max_depth:
            return

        # 检查是否是terminal节点
        if hasattr(node, 'is_terminal') and node.is_terminal:
            # 从sub_answers中提取最终答案
            if hasattr(node, 'sub_answers') and node.sub_answers:
                # 使用最后一个sub_answer（通常是最终答案）
                last_sub_answer = node.sub_answers[-1]
                if last_sub_answer and 'answer is' in last_sub_answer.lower():
                    # 提取"The answer is X"中的X（使用最后一个匹配）
                    import re
                    matches = re.findall(r'answer is\s+([^.\[]+)', last_sub_answer, re.IGNORECASE)
                    if matches:
                        # 使用最后一个匹配的答案
                        answer_text = matches[-1].strip()
                        terminal_answers.append(answer_text)
            return

        # 递归遍历子节点
        if hasattr(node, 'children') and node.children:
            for child in node.children:
                collect_terminal_answers(child, depth+1, max_depth)

    # 从根节点开始收集
    collect_terminal_answers(tree_root)

    # 通过投票选择最终答案
    if terminal_answers:
        vote_counts = Counter(terminal_answers)
        most_common = vote_counts.most_common(1)[0]
        return most_common[0], vote_counts

    return None, None

def extract_number(answer_text):
    """从答案文本中提取数字"""
    if not answer_text:
        return None

    import re
    # 尝试直接转换
    try:
        return float(answer_text)
    except:
        pass

    # 提取数字
    numbers = re.findall(r'-?\d+\.?\d*', answer_text)
    if numbers:
        try:
            return float(numbers[-1])
        except:
            return None
    return None

def main():
    # 路径配置
    output_dir = 'newoutputs/v5.4/amc23/qwen30b_r8'
    tree_dir = os.path.join(output_dir, 'tree_results')
    gen_file = os.path.join(output_dir, 'generation.json')

    # 加载问题数据
    with open(gen_file, 'r', encoding='utf-8') as f:
        problems = json.load(f)

    print(f"总题数: {len(problems)}")
    print("=" * 70)

    results = []
    correct = 0
    total_valid = 0

    for problem_id, problem_data in problems.items():
        tree_file = os.path.join(tree_dir, f'{problem_id}.pkl')

        if not os.path.exists(tree_file):
            print(f"[{problem_id}] 树文件不存在")
            results.append({
                'id': int(problem_id),
                'ground_truth': problem_data['answer'],
                'predicted': None,
                'correct': False,
                'error': 'Tree file not found'
            })
            continue

        # 加载树
        try:
            with open(tree_file, 'rb') as f:
                tree_root = pickle.load(f)

            # 提取答案
            final_answer, vote_counts = extract_answer_from_tree(tree_root)
            predicted_num = extract_number(final_answer) if final_answer else None
            ground_truth = problem_data['answer']

            # 判断正确性
            is_correct = False
            if predicted_num is not None and ground_truth is not None:
                is_correct = abs(predicted_num - ground_truth) < 1e-5
                total_valid += 1
                if is_correct:
                    correct += 1

            status = "CORRECT" if is_correct else "WRONG"
            print(f"[{problem_id}] {status} pred={predicted_num}, gold={ground_truth}")

            results.append({
                'id': int(problem_id),
                'ground_truth': ground_truth,
                'predicted': predicted_num,
                'predicted_text': final_answer,
                'vote_counts': dict(vote_counts) if vote_counts else None,
                'correct': is_correct
            })

        except Exception as e:
            print(f"[{problem_id}] 错误: {e}")
            results.append({
                'id': int(problem_id),
                'ground_truth': problem_data['answer'],
                'predicted': None,
                'correct': False,
                'error': str(e)
            })

    # 计算准确率
    accuracy = correct / total_valid if total_valid > 0 else 0

    print("=" * 70)
    print(f"总题数: {len(problems)}")
    print(f"有效预测: {total_valid}")
    print(f"正确数: {correct}")
    print(f"准确率: {100*accuracy:.2f}%")
    print("=" * 70)

    # 保存结果
    output_file = os.path.join(output_dir, 'extracted_results.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'total': len(problems),
            'valid': total_valid,
            'correct': correct,
            'accuracy': accuracy,
            'results': results
        }, f, indent=2, ensure_ascii=False)

    print(f"结果已保存到: {output_file}")

if __name__ == "__main__":
    main()
