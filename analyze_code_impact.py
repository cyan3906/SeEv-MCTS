import json

def normalize(s):
    if not s:
        return ''
    s = str(s).lower().replace(' ', '').replace('$', '')
    s = s.replace('\\', '')
    return s

# 读取两组结果
print('Loading results...')
with open('D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev/newoutputs/unclear_48_no_code_qwen30b/results.jsonl', 'r', encoding='utf-8') as f:
    no_code = {str(r['id']): r for r in [json.loads(line) for line in f if line.strip()] if not r.get('error')}

with open('D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev/newoutputs/math500_level5_vpw_v5_4_qwen30b/results.jsonl', 'r', encoding='utf-8') as f:
    all_with_code = [json.loads(line) for line in f if line.strip()]
    with_code = {str(r['id']): r for r in all_with_code if str(r.get('id', '')) in no_code and not r.get('error')}

print(f'Loaded {len(with_code)} with-code and {len(no_code)} no-code results')
print()

def has_correct_answer(result):
    """Check if correct answer is in terminal answers"""
    gold_norm = normalize(result.get('gold', ''))
    for ans in result.get('terminal_answers', []):
        ans_norm = normalize(str(ans))
        if gold_norm and ans_norm and (gold_norm in ans_norm or ans_norm in gold_norm):
            return True
    return False

# 分类分析
print('='*80)
print('DETAILED ANALYSIS: Where Code Helps/Hurts')
print('='*80)
print()

# Case 1: 代码帮助探索（有代码生成了，无代码没生成）
code_helped_exploration = []
for id in with_code:
    if id in no_code:
        with_has = has_correct_answer(with_code[id])
        no_has = has_correct_answer(no_code[id])
        if with_has and not no_has:
            code_helped_exploration.append({
                'id': id,
                'gold': with_code[id].get('gold'),
                'with_correct': with_code[id].get('correct'),
                'no_correct': no_code[id].get('correct'),
                'question': with_code[id].get('question', '')[:80]
            })

print(f'1. CODE HELPED EXPLORATION ({len(code_helped_exploration)} cases):')
print(f'   Code generated correct answer, no-code did not')
print()
for i, case in enumerate(code_helped_exploration, 1):
    print(f'{i}. {case["id"]}')
    print(f'   Gold: {case["gold"]}')
    print(f'   With-code result: {"CORRECT" if case["with_correct"] else "WRONG"}')
    print(f'   No-code result: {"CORRECT" if case["no_correct"] else "WRONG"}')
    print(f'   Q: {case["question"]}...')
    print()

# Case 2: 代码干扰投票（都生成了正确答案，但有代码投票失败）
code_hurt_voting = []
for id in with_code:
    if id in no_code:
        with_has = has_correct_answer(with_code[id])
        no_has = has_correct_answer(no_code[id])
        with_correct = with_code[id].get('correct')
        no_correct = no_code[id].get('correct')

        if with_has and no_has:  # 都生成了
            if not with_correct and no_correct:  # 有代码投票失败，无代码成功
                code_hurt_voting.append({
                    'id': id,
                    'gold': with_code[id].get('gold'),
                    'with_pred': with_code[id].get('pred'),
                    'no_pred': no_code[id].get('pred'),
                    'question': with_code[id].get('question', '')[:80]
                })

print(f'2. CODE HURT VOTING ({len(code_hurt_voting)} cases):')
print(f'   Both generated correct, but code voted wrong while no-code voted correct')
print()
for i, case in enumerate(code_hurt_voting, 1):
    print(f'{i}. {case["id"]}')
    print(f'   Gold: {case["gold"]}')
    print(f'   With-code pred: {case["with_pred"]} (WRONG)')
    print(f'   No-code pred: {case["no_pred"]} (CORRECT)')
    print(f'   Q: {case["question"]}...')
    print()

# Case 3: 代码帮助投票（都生成了，但无代码投票失败）
code_helped_voting = []
for id in with_code:
    if id in no_code:
        with_has = has_correct_answer(with_code[id])
        no_has = has_correct_answer(no_code[id])
        with_correct = with_code[id].get('correct')
        no_correct = no_code[id].get('correct')

        if with_has and no_has:  # 都生成了
            if with_correct and not no_correct:  # 有代码成功，无代码失败
                code_helped_voting.append({
                    'id': id,
                    'gold': with_code[id].get('gold'),
                    'with_pred': with_code[id].get('pred'),
                    'no_pred': no_code[id].get('pred'),
                    'question': with_code[id].get('question', '')[:80]
                })

print(f'3. CODE HELPED VOTING ({len(code_helped_voting)} cases):')
print(f'   Both generated correct, but no-code voted wrong while code voted correct')
print()
for i, case in enumerate(code_helped_voting, 1):
    print(f'{i}. {case["id"]}')
    print(f'   Gold: {case["gold"]}')
    print(f'   With-code pred: {case["with_pred"]} (CORRECT)')
    print(f'   No-code pred: {case["no_pred"]} (WRONG)')
    print(f'   Q: {case["question"]}...')
    print()

# Case 4: 无代码帮助探索（无代码生成了，有代码没生成）
no_code_helped = []
for id in with_code:
    if id in no_code:
        with_has = has_correct_answer(with_code[id])
        no_has = has_correct_answer(no_code[id])
        if no_has and not with_has:
            no_code_helped.append({
                'id': id,
                'gold': no_code[id].get('gold'),
                'question': no_code[id].get('question', '')[:80]
            })

print(f'4. NO-CODE BETTER EXPLORATION ({len(no_code_helped)} cases):')
print(f'   No-code generated correct, with-code did not')
print()
for i, case in enumerate(no_code_helped, 1):
    print(f'{i}. {case["id"]}')
    print(f'   Gold: {case["gold"]}')
    print(f'   Q: {case["question"]}...')
    print()

# 总结
print('='*80)
print('SUMMARY:')
print('='*80)
print(f'Code helped exploration: {len(code_helped_exploration)} (+2 correct generated)')
print(f'Code hurt voting: {len(code_hurt_voting)} (interference)')
print(f'Code helped voting: {len(code_helped_voting)} (boost worked)')
print(f'No-code better exploration: {len(no_code_helped)} (code missed)')
print()
print(f'Net effect on exploration: {len(code_helped_exploration) - len(no_code_helped):+d} problems')
print(f'Net effect on voting: {len(code_helped_voting) - len(code_hurt_voting):+d} problems')
print(f'Overall net effect: 0 (both got 16/41 correct)')
