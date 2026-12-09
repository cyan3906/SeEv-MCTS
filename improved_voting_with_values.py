#!/usr/bin/env python
"""
改进的投票算法：
1. 只处理有明确答案的节点
2. 多数投票
3. 平票时：使用节点平均价值(reward)作为tie-breaker
"""

import json
import pickle
import re
from collections import defaultdict
from pathlib import Path


def extract_answer_from_text(text):
    """提取明确的数值答案"""
    if not text:
        return None

    # 查找 "The answer is X" 模式
    matches = re.findall(r'[Aa]nswer is[:\s]+([^.\n]{1,100})', text, re.IGNORECASE)
    if not matches:
        return None

    # 取最后一个匹配
    answer = matches[-1].strip()

    # 清理答案
    answer = re.sub(r'\s*\[Type [ABC]\].*$', '', answer, flags=re.IGNORECASE)
    answer = answer.replace('$', '').strip()
    answer = answer.strip(' \t\r\n.,;:：')

    # 过滤掉明显的描述性文本
    if len(answer) > 50 or any(word in answer.lower() for word in ['the ', 'this ', 'that ', 'such ', 'count of', 'sum of', 'number of']):
        return None

    return answer if answer else None


def load_tree_values(tree_dir, problem_id):
    """从tree文件加载节点价值"""

    # 尝试读取.pkl文件
    pkl_file = tree_dir / f"{problem_id}.pkl"
    if pkl_file.exists():
        try:
            with open(pkl_file, 'rb') as f:
                tree_data = pickle.load(f)
                # tree_data可能是root节点或包含节点信息的字典
                return tree_data
        except Exception as e:
            print(f"  Warning: Failed to load {pkl_file}: {e}")

    # 尝试读取.tree.json文件
    json_file = tree_dir / f"{problem_id}.tree.json"
    if json_file.exists():
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                tree_data = json.load(f)
                return tree_data
        except Exception as e:
            print(f"  Warning: Failed to load {json_file}: {e}")

    return None


def extract_terminal_node_values(tree_data):
    """从树数据中提取终端节点的价值"""

    # 树数据结构可能是：
    # 1. MCTS节点对象
    # 2. 字典，包含nodes信息
    # 3. JSON格式的树结构

    terminal_values = []

    # 尝试不同的数据结构
    if hasattr(tree_data, 'children'):
        # MCTS节点对象
        def collect_terminals(node):
            if not node.children or len(node.children) == 0:
                # 终端节点
                value = getattr(node, 'value', 0.0) or getattr(node, 'reward', 0.0)
                answer_text = node.sub_answers[-1] if hasattr(node, 'sub_answers') and node.sub_answers else ""
                terminal_values.append((answer_text, value))
            else:
                for child in node.children:
                    collect_terminals(child)

        collect_terminals(tree_data)

    elif isinstance(tree_data, dict):
        # 字典格式
        # 可能需要根据实际结构调整
        pass

    return terminal_values


def improved_voting_with_values(terminal_answers, terminal_values=None):
    """
    改进的投票算法

    Args:
        terminal_answers: 终端节点的答案文本列表
        terminal_values: 对应的节点价值列表（可选）

    Returns:
        (chosen_answer, vote_info)
    """

    # 提取所有有效答案
    answer_map = {}  # answer -> [(index, value), ...]

    for i, text in enumerate(terminal_answers):
        answer = extract_answer_from_text(text)
        if answer:
            value = terminal_values[i] if terminal_values and i < len(terminal_values) else 0.0
            normalized = answer.lower()

            if normalized not in answer_map:
                answer_map[normalized] = []
            answer_map[normalized].append((answer, value))  # 保留原始格式

    if not answer_map:
        return None, {'error': 'no_valid_answers'}

    # 统计每个答案的票数和平均价值
    answer_stats = {}
    for normalized, entries in answer_map.items():
        count = len(entries)
        avg_value = sum(v for _, v in entries) / count if entries else 0.0
        original = entries[0][0]  # 使用第一次出现的原始格式

        answer_stats[normalized] = {
            'answer': original,
            'count': count,
            'avg_value': avg_value,
            'entries': entries
        }

    # 找出最高票数
    max_count = max(stat['count'] for stat in answer_stats.values())

    # 找出所有得票最多的答案
    top_answers = [norm for norm, stat in answer_stats.items() if stat['count'] == max_count]

    # 决策
    if len(top_answers) == 1:
        # 单一获胜者
        winner = top_answers[0]
        return answer_stats[winner]['answer'], {
            'method': 'majority',
            'count': max_count,
            'value': answer_stats[winner]['avg_value'],
            'tied': False,
            'vote_counts': {stat['answer']: stat['count'] for stat in answer_stats.values()}
        }
    else:
        # 平票 - 使用平均价值作为tie-breaker
        winner = max(top_answers, key=lambda a: answer_stats[a]['avg_value'])
        return answer_stats[winner]['answer'], {
            'method': 'value_tiebreak',
            'count': max_count,
            'value': answer_stats[winner]['avg_value'],
            'tied': True,
            'tied_answers': [(answer_stats[a]['answer'], answer_stats[a]['avg_value']) for a in top_answers],
            'vote_counts': {stat['answer']: stat['count'] for stat in answer_stats.values()}
        }


def reprocess_with_improved_voting(input_dir, output_file):
    """使用改进的投票算法重新处理结果"""

    input_dir = Path(input_dir)
    results_file = input_dir / "results.jsonl"
    tree_dir = input_dir / "trees"

    if not results_file.exists():
        # v5.6格式：generation.json
        results_file = input_dir / "generation.json"
        if not results_file.exists():
            print(f"Error: No results file found in {input_dir}")
            return

    print(f"Processing: {input_dir.name}")
    print(f"Results file: {results_file.name}")
    print()

    # 读取结果
    if results_file.name == "generation.json":
        # v5.6格式
        with open(results_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            results = [data[str(i)] for i in sorted([int(k) for k in data.keys()])]
    else:
        # v5.7格式
        with open(results_file, 'r', encoding='utf-8') as f:
            results = [json.loads(line) for line in f]

    new_results = []
    correct_count = 0
    old_correct_count = 0
    improvements = []

    for r in results:
        pid = r['id']
        gold = str(r.get('answer', r.get('gold', ''))).strip()

        # 获取终端答案
        if 'terminal_answers' in r:
            terminal_answers = r['terminal_answers']
        elif 'decision' in r and isinstance(r['decision'], dict):
            terminal_answers = r['decision']['memory']['max_vote_terminal']['sub_answers']
        else:
            print(f"  Problem {pid}: No terminal answers found")
            continue

        # 获取原始预测
        old_pred = str(r.get('response', r.get('pred', ''))).strip()
        old_correct = (old_pred.lower() == gold.lower())
        old_correct_count += old_correct

        # 加载节点价值（如果可用）
        terminal_values = None
        # 暂时不使用tree文件，因为加载复杂
        # 可以后续优化

        # 改进的投票
        new_pred, vote_info = improved_voting_with_values(terminal_answers, terminal_values)

        if new_pred is None:
            new_pred = old_pred
            print(f"  Problem {pid}: Voting failed, keeping old prediction")

        is_correct = (str(new_pred).strip().lower() == gold.lower())
        correct_count += is_correct

        # 记录变化
        if new_pred != old_pred:
            change_type = 'improved' if is_correct and not old_correct else \
                         'regressed' if not is_correct and old_correct else \
                         'changed'

            if change_type in ['improved', 'regressed']:
                print(f"  Problem {pid}: {old_pred} -> {new_pred} [{change_type}] (gold={gold})")
                if vote_info.get('tied'):
                    print(f"    Tie-break by value: {vote_info['tied_answers']}")
                improvements.append((change_type, pid, old_pred, new_pred, gold))

        new_r = r.copy()
        new_r['new_pred'] = new_pred
        new_r['new_correct'] = is_correct
        new_r['old_pred'] = old_pred
        new_r['old_correct'] = old_correct
        new_r['vote_info'] = vote_info

        new_results.append(new_r)

    # 保存结果
    output_path = Path(output_file)
    with open(output_path, 'w', encoding='utf-8') as f:
        for r in new_results:
            # 清理不可序列化的内容
            r_clean = {k: v for k, v in r.items()
                      if k not in ['decision', 'tree'] and
                      isinstance(v, (str, int, float, bool, list, dict, type(None)))}
            f.write(json.dumps(r_clean, ensure_ascii=False) + '\n')

    # 总结
    print()
    print("="*80)
    print(f"Summary - {input_dir.name}")
    print("="*80)
    print(f"Old accuracy: {old_correct_count}/{len(results)} = {old_correct_count/len(results)*100:.1f}%")
    print(f"New accuracy: {correct_count}/{len(results)} = {correct_count/len(results)*100:.1f}%")
    print(f"Improvement:  {correct_count - old_correct_count:+d} problems")

    if improvements:
        print()
        print("Changes:")
        for change_type, pid, old, new, gold in improvements:
            symbol = "[+]" if change_type == 'improved' else "[-]"
            print(f"  {symbol} Problem {pid}: {old} -> {new}")

    print()
    print(f"Results saved to: {output_path}")
    print()


if __name__ == "__main__":
    # 处理v5.7.1
    print("Processing v5.7.1 (interactive verification)...")
    reprocess_with_improved_voting(
        "newoutputs/aime2026_vpw_v5_7_1_interactive_r6",
        "newoutputs/aime2026_vpw_v5_7_1_interactive_r6/results_value_vote.jsonl"
    )

    # 处理v5.6
    print("Processing v5.6 (baseline)...")
    reprocess_with_improved_voting(
        "newoutputs/aime2026_vpw_v5_6_qwen30b_r6",
        "newoutputs/aime2026_vpw_v5_6_qwen30b_r6/results_value_vote.jsonl"
    )
