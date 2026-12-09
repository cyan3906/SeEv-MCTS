#!/usr/bin/env python
"""
改进的投票算法：修复答案清理bug并重新投票
主要改进：
1. 正确处理[Type X]标签
2. 更好的答案归一化
3. 改进的平票处理
"""

import json
import re
from collections import Counter


def improved_clean_answer(text):
    """改进的答案清理函数"""

    # 提取 "The answer is X" 中的答案
    match = re.search(r'[Tt]he answer is[:\s]+([^.\n]+)', text, re.IGNORECASE)
    if not match:
        return None

    answer = match.group(1).strip()

    # 移除类型标签 [Type A], [Type B], [Type C]
    answer = re.sub(r'\s*\[Type [ABC]\].*$', '', answer, flags=re.IGNORECASE)

    # 移除尾部标点
    answer = answer.strip(' \t\r\n.,;:：')

    # 移除LaTeX包装
    answer = answer.replace('$', '').strip()

    return answer if answer else None


def improved_vote(terminal_answers):
    """改进的投票算法"""

    # 提取所有答案
    extracted = []
    for ans in terminal_answers:
        cleaned = improved_clean_answer(ans)
        if cleaned:
            extracted.append(cleaned)

    if not extracted:
        return None, {}

    # 归一化（转小写）
    normalized = [ans.lower() for ans in extracted]

    # 统计票数
    counter = Counter(normalized)

    # 获取最高票数
    max_count = max(counter.values())
    winners = [ans for ans, count in counter.items() if count == max_count]

    # 如果有平票，返回所有得票最多的答案
    if len(winners) > 1:
        # 平票：选择最先出现的
        for ans in normalized:
            if ans in winners:
                # 返回原始格式（非归一化）
                original_index = normalized.index(ans)
                return extracted[original_index], {
                    'vote_counts': dict(counter),
                    'tied': True,
                    'tied_answers': winners,
                    'max_count': max_count
                }

    # 单一获胜者
    winner_normalized = counter.most_common(1)[0][0]
    winner_index = normalized.index(winner_normalized)

    return extracted[winner_index], {
        'vote_counts': dict(counter),
        'tied': False,
        'max_count': max_count
    }


def reprocess_with_improved_voting(input_jsonl, output_jsonl):
    """使用改进的投票算法重新处理结果"""

    print("=" * 80)
    print("改进投票算法重新处理")
    print("=" * 80)
    print()

    # 读取原始结果
    with open(input_jsonl, 'r', encoding='utf-8') as f:
        results = [json.loads(line) for line in f]

    print(f"加载了 {len(results)} 道题目")
    print()

    new_results = []
    correct_count = 0
    changed_count = 0
    old_correct_count = sum(1 for r in results if r['correct'])

    # 详细案例
    significant_changes = []

    for i, r in enumerate(results, 1):
        problem_id = r['id']
        gold = str(r['gold'])
        old_pred = str(r['pred'])
        terminal_answers = r.get('terminal_answers', [])

        # 改进的投票
        new_pred, vote_info = improved_vote(terminal_answers)

        if new_pred is None:
            new_pred = old_pred
            print(f"[{i}/{len(results)}] 题 {problem_id}: 投票失败，保留原结果")
        else:
            print(f"[{i}/{len(results)}] 题 {problem_id}")
            print(f"  Gold: {gold}")
            print(f"  Old: {old_pred}")
            print(f"  New: {new_pred}")

            # 显示投票详情
            if vote_info.get('tied'):
                print(f"  投票: 平票 ({vote_info['max_count']}票) - {vote_info['tied_answers'][:3]}")
            else:
                top_3 = sorted(vote_info['vote_counts'].items(), key=lambda x: x[1], reverse=True)[:3]
                print(f"  投票: {dict(top_3)}")

        # 检查正确性
        is_correct = (str(new_pred).strip().lower() == gold.strip().lower())
        was_correct = r['correct']

        if is_correct:
            correct_count += 1
            if not was_correct:
                print(f"  -> [OK] 现在正确了！（原来错误）")
                significant_changes.append(('fixed', problem_id, old_pred, new_pred, gold))
        else:
            if was_correct:
                print(f"  -> [X] 现在错误了（原来正确）")
                significant_changes.append(('broken', problem_id, old_pred, new_pred, gold))
            else:
                print(f"  -> 仍然错误")

        if str(new_pred).strip() != old_pred.strip():
            changed_count += 1

        # 保存新结果
        new_r = r.copy()
        new_r['pred'] = new_pred
        new_r['correct'] = is_correct
        new_r['old_pred'] = old_pred
        new_r['old_correct'] = was_correct
        new_r['voting_method'] = 'improved_rule'
        new_r['vote_info'] = vote_info

        new_results.append(new_r)
        print()

    # 保存结果
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for r in new_results:
            # vote_info可能包含不可JSON序列化的内容，需要清理
            r_copy = r.copy()
            if 'vote_info' in r_copy and r_copy['vote_info']:
                r_copy['vote_info'] = {k: v for k, v in r_copy['vote_info'].items()
                                       if isinstance(v, (str, int, float, bool, list, dict))}
            f.write(json.dumps(r_copy, ensure_ascii=False) + '\n')

    # 总结
    print("=" * 80)
    print("总结")
    print("=" * 80)
    print(f"原始准确率: {old_correct_count}/{len(results)} = {old_correct_count/len(results)*100:.1f}%")
    print(f"新准确率:   {correct_count}/{len(results)} = {correct_count/len(results)*100:.1f}%")
    print(f"改变的预测: {changed_count}/{len(results)}")
    print(f"提升:       {correct_count - old_correct_count:+d} 题")
    print()

    if significant_changes:
        print("重要变化:")
        for change_type, pid, old, new, gold in significant_changes:
            if change_type == 'fixed':
                print(f"  [OK] 题{pid}: {old} -> {new} (gold={gold})")
            else:
                print(f"  [X] 题{pid}: {old} -> {new} (gold={gold})")
        print()

    print(f"结果已保存到: {output_jsonl}")


if __name__ == "__main__":
    input_file = "newoutputs/aime2026_vpw_v5_7_1_interactive_r6/results.jsonl"
    output_file = "newoutputs/aime2026_vpw_v5_7_1_interactive_r6/results_improved_vote.jsonl"

    reprocess_with_improved_voting(input_file, output_file)
