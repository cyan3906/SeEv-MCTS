import json

def normalize(s):
    if not s:
        return ''
    s = str(s).lower().replace(' ', '').replace('$', '')
    s = s.replace('\\', '')
    return s

# 读取有代码版本（134题完整实验）
print('Loading with-code results...')
with open('D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev/newoutputs/math500_level5_vpw_v5_4_qwen30b/results.jsonl', 'r', encoding='utf-8') as f:
    all_with_code = [json.loads(line) for line in f if line.strip()]

# 读取48个不明确任务的ID
with open('D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev/unclear_task_ids.txt', 'r') as f:
    unclear_ids = {line.strip() for line in f if line.strip()}

# 过滤出这48个任务
with_code_unclear = []
for r in all_with_code:
    if str(r.get('id', '')) in unclear_ids:
        with_code_unclear.append(r)

print(f'Found {len(with_code_unclear)} matching problems')
print()

print('='*80)
print('COMPARISON: With-Code vs No-Code (Same unclear tasks)')
print('='*80)
print()

# 分析有代码版本
has_correct_in_terminals = 0
total_valid = 0
voting_failed = 0
never_generated = 0

for r in with_code_unclear:
    if r.get('error'):
        continue

    total_valid += 1
    gold = r.get('gold', '')
    gold_norm = normalize(gold)
    terminal_ans = r.get('terminal_answers', [])
    is_correct = r.get('correct', False)

    # Check if correct answer is in terminals
    found_correct = False
    for ans in terminal_ans:
        ans_norm = normalize(str(ans))
        if gold_norm and ans_norm and (gold_norm in ans_norm or ans_norm in gold_norm):
            found_correct = True
            break

    if found_correct:
        has_correct_in_terminals += 1
        if not is_correct:
            voting_failed += 1
    else:
        never_generated += 1

print(f'WITH CODE ({len(with_code_unclear)} problems):')
print(f'  Valid: {total_valid}')
print(f'  Generated correct answer: {has_correct_in_terminals}/{total_valid} ({has_correct_in_terminals/total_valid*100:.1f}%)')
print(f'    - Voting succeeded: {has_correct_in_terminals - voting_failed}')
print(f'    - Voting failed: {voting_failed}')
print(f'  Never generated: {never_generated}/{total_valid} ({never_generated/total_valid*100:.1f}%)')

correct = sum(1 for r in with_code_unclear if r.get('correct') and not r.get('error'))
print(f'  Final accuracy: {correct}/{total_valid} = {correct/total_valid*100:.1f}%')
print()

# Terminal count
terminal_counts = [len(r.get('terminal_answers', [])) for r in with_code_unclear if not r.get('error')]
if terminal_counts:
    avg_terminals = sum(terminal_counts) / len(terminal_counts)
    print(f'  Avg terminals: {avg_terminals:.1f} (range: {min(terminal_counts)}-{max(terminal_counts)})')

print()
print('='*80)
print('NO CODE (41 problems) - Reference:')
print('='*80)
print('  Generated correct answer: 28/41 (68.3%)')
print('    - Voting succeeded: 16')
print('    - Voting failed: 12')
print('  Never generated: 13/41 (31.7%)')
print('  Final accuracy: 16/41 = 39.0%')
print('  Avg terminals: 7.9')
print()

print('='*80)
print('KEY COMPARISONS:')
print('='*80)
print(f'1. Terminal count:')
print(f'   With-code: {avg_terminals:.1f} vs No-code: 7.9')
diff = avg_terminals - 7.9
if diff > 1:
    print(f'   => Code verification adds {diff:.1f} more candidates')
else:
    print(f'   => Similar exploration breadth')
print()

print(f'2. Correct answer generation rate:')
gen_rate_with = has_correct_in_terminals/total_valid*100
print(f'   With-code: {gen_rate_with:.1f}% vs No-code: 68.3%')
if gen_rate_with > 68.3:
    print(f'   => Code helps exploration (+{gen_rate_with - 68.3:.1f}%)')
elif gen_rate_with < 68.3:
    print(f'   => Code hurts exploration ({gen_rate_with - 68.3:.1f}%)')
else:
    print(f'   => Similar exploration quality')
print()

print(f'3. Voting success rate (when correct answer exists):')
voting_success_with = (has_correct_in_terminals - voting_failed) / has_correct_in_terminals * 100 if has_correct_in_terminals > 0 else 0
voting_success_no = 16 / 28 * 100  # 57.1%
print(f'   With-code: {voting_success_with:.1f}% vs No-code: {voting_success_no:.1f}%')
if voting_success_with < voting_success_no:
    print(f'   => Code interferes with voting ({voting_success_with - voting_success_no:.1f}%)')
else:
    print(f'   => Similar or better voting')
print()

print(f'4. Final accuracy:')
acc_with = correct/total_valid*100
print(f'   With-code: {acc_with:.1f}% vs No-code: 39.0%')
print(f'   Difference: {acc_with - 39.0:+.1f}%')
print()

print('='*80)
print('CONCLUSION:')
print('='*80)
if gen_rate_with < 68.3 and acc_with <= 39.0:
    print('=> Code verification HURTS both exploration and final accuracy')
    print('=> Recommendation: DISABLE code verification')
elif gen_rate_with > 68.3 and acc_with <= 39.0:
    print('=> Code helps exploration BUT hurts voting/selection')
    print('=> Problem: Code candidates interfere with voting')
elif gen_rate_with <= 68.3 and acc_with > 39.0:
    print('=> Code does not help exploration BUT improves voting somehow')
    print('=> Unusual pattern, needs investigation')
else:
    print('=> Results inconclusive or similar')
