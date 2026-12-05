import json
import re

def normalize(s):
    if not s:
        return ''
    s = str(s).lower().replace(' ', '').replace('$', '')
    s = s.replace('\\', '')
    return s

# 分析无代码版本
print('='*80)
print('Terminal Answers Analysis: 是否包含正确答案？')
print('='*80)
print()

file_path = 'D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev/newoutputs/unclear_48_no_code_qwen30b/results.jsonl'

with open(file_path, 'r', encoding='utf-8') as f:
    results = [json.loads(line) for line in f if line.strip()]

# 分析每题的terminal answers
has_correct_in_terminals = 0
total_valid = 0
voting_failed = 0  # 有正确答案但投票选错了
never_generated = 0  # 从未生成正确答案

voting_failed_cases = []

for r in results:
    if r.get('error'):
        continue

    total_valid += 1
    gold = r.get('gold', '')
    gold_norm = normalize(gold)
    terminal_ans = r.get('terminal_answers', [])
    is_correct = r.get('correct', False)

    # 检查terminal answers中是否有正确答案
    found_correct = False
    correct_ans_index = -1
    for i, ans in enumerate(terminal_ans):
        ans_norm = normalize(str(ans))
        # 更宽松的匹配
        if gold_norm and ans_norm and (gold_norm in ans_norm or ans_norm in gold_norm):
            found_correct = True
            correct_ans_index = i
            break

    if found_correct:
        has_correct_in_terminals += 1
        if not is_correct:
            voting_failed += 1
            voting_failed_cases.append({
                'id': r['id'],
                'gold': gold,
                'pred': r.get('pred', ''),
                'correct_index': correct_ans_index,
                'total_terminals': len(terminal_ans)
            })
    else:
        never_generated += 1

print(f'No-code version (41 problems) analysis:')
print(f'  Total valid: {total_valid}')
print()
print(f'  [+] Correct answer IN terminals: {has_correct_in_terminals} ({has_correct_in_terminals/total_valid*100:.1f}%)')
print(f'      - Voting succeeded: {has_correct_in_terminals - voting_failed}')
print(f'      - Voting failed: {voting_failed}')
print()
print(f'  [-] Never generated correct: {never_generated} ({never_generated/total_valid*100:.1f}%)')
print()

print('='*80)
print('Diagnosis:')
print('='*80)

if never_generated / total_valid > 0.5:
    print(f'Main issue: Insufficient exploration')
    print(f'  - {never_generated/total_valid*100:.1f}% problems never generated correct answer')
    print(f'  - Tree exploration did not cover correct answer')
    print(f'  - Solution: Increase rollouts, increase tree_width')
else:
    print(f'Main issue: Voting mechanism')
    print(f'  - {has_correct_in_terminals/total_valid*100:.1f}% problems generated correct answer')
    print(f'  - But {voting_failed} problems voted wrong ({voting_failed/has_correct_in_terminals*100:.1f}%)')
    print(f'  - Solution: Improve voting algorithm, improve reward model')

print()
print('='*80)
print('Voting failure cases (first 5):')
print('='*80)
for i, case in enumerate(voting_failed_cases[:5], 1):
    print(f'{i}. {case["id"]}')
    print(f'   Gold: {case["gold"]}')
    print(f'   Pred: {case["pred"]} (错误)')
    print(f'   正确答案在第{case["correct_index"]+1}/{case["total_terminals"]}个terminal答案中')
    print()
