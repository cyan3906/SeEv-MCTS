import json

def normalize(s):
    if not s:
        return ''
    s = str(s).lower().replace(' ', '').replace('$', '')
    s = s.replace('\\', '')
    return s

# 读取无代码版本的41题
print('Loading no-code results (41 problems)...')
with open('D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev/newoutputs/unclear_48_no_code_qwen30b/results.jsonl', 'r', encoding='utf-8') as f:
    no_code_results = [json.loads(line) for line in f if line.strip()]

# 提取这41题的ID
no_code_ids = {str(r.get('id', '')) for r in no_code_results if not r.get('error')}
print(f'No-code: {len(no_code_ids)} valid problems')

# 读取有代码版本
print('Loading with-code results (134 problems)...')
with open('D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev/newoutputs/math500_level5_vpw_v5_4_qwen30b/results.jsonl', 'r', encoding='utf-8') as f:
    with_code_all = [json.loads(line) for line in f if line.strip()]

# 过滤出相同的41题
with_code_41 = []
for r in with_code_all:
    if str(r.get('id', '')) in no_code_ids:
        with_code_41.append(r)

print(f'With-code: found {len(with_code_41)} matching problems')
print()

# 分析函数
def analyze_results(results, name):
    total_valid = 0
    has_correct_in_terminals = 0
    voting_failed = 0
    never_generated = 0

    for r in results:
        if r.get('error'):
            continue

        total_valid += 1
        gold = r.get('gold', '')
        gold_norm = normalize(gold)
        terminal_ans = r.get('terminal_answers', [])
        is_correct = r.get('correct', False)

        # Check if correct answer in terminals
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

    correct = sum(1 for r in results if r.get('correct') and not r.get('error'))
    terminal_counts = [len(r.get('terminal_answers', [])) for r in results if not r.get('error')]
    avg_terminals = sum(terminal_counts) / len(terminal_counts) if terminal_counts else 0

    return {
        'name': name,
        'total': total_valid,
        'generated_correct': has_correct_in_terminals,
        'voting_succeeded': has_correct_in_terminals - voting_failed,
        'voting_failed': voting_failed,
        'never_generated': never_generated,
        'final_correct': correct,
        'avg_terminals': avg_terminals
    }

# 分析两组数据
print('='*80)
print('EXACT COMPARISON: Same 41 Problems')
print('='*80)
print()

no_code_stats = analyze_results(no_code_results, 'No-code')
with_code_stats = analyze_results(with_code_41, 'With-code')

# 打印结果
for stats in [with_code_stats, no_code_stats]:
    print(f'{stats["name"].upper()} ({stats["total"]} problems):')
    print(f'  Avg terminals: {stats["avg_terminals"]:.1f}')
    print(f'  Generated correct: {stats["generated_correct"]}/{stats["total"]} ({stats["generated_correct"]/stats["total"]*100:.1f}%)')
    print(f'    - Voting succeeded: {stats["voting_succeeded"]}')
    print(f'    - Voting failed: {stats["voting_failed"]}')
    print(f'  Never generated: {stats["never_generated"]}/{stats["total"]} ({stats["never_generated"]/stats["total"]*100:.1f}%)')
    print(f'  Final accuracy: {stats["final_correct"]}/{stats["total"]} = {stats["final_correct"]/stats["total"]*100:.1f}%')
    print()

# 对比分析
print('='*80)
print('COMPARISON:')
print('='*80)

diff_terminals = with_code_stats['avg_terminals'] - no_code_stats['avg_terminals']
diff_gen_rate = (with_code_stats['generated_correct']/with_code_stats['total'] -
                 no_code_stats['generated_correct']/no_code_stats['total']) * 100
diff_vote_rate = ((with_code_stats['voting_succeeded']/with_code_stats['generated_correct'] if with_code_stats['generated_correct'] > 0 else 0) -
                  (no_code_stats['voting_succeeded']/no_code_stats['generated_correct'] if no_code_stats['generated_correct'] > 0 else 0)) * 100
diff_acc = (with_code_stats['final_correct']/with_code_stats['total'] -
            no_code_stats['final_correct']/no_code_stats['total']) * 100

print(f'1. Terminals: {with_code_stats["avg_terminals"]:.1f} vs {no_code_stats["avg_terminals"]:.1f}')
print(f'   Difference: {diff_terminals:+.1f} candidates')

print(f'2. Correct answer generation: {with_code_stats["generated_correct"]/with_code_stats["total"]*100:.1f}% vs {no_code_stats["generated_correct"]/no_code_stats["total"]*100:.1f}%')
print(f'   Difference: {diff_gen_rate:+.1f}%')

print(f'3. Voting success rate: {with_code_stats["voting_succeeded"]/with_code_stats["generated_correct"]*100:.1f}% vs {no_code_stats["voting_succeeded"]/no_code_stats["generated_correct"]*100:.1f}%')
print(f'   Difference: {diff_vote_rate:+.1f}%')

print(f'4. Final accuracy: {with_code_stats["final_correct"]/with_code_stats["total"]*100:.1f}% vs {no_code_stats["final_correct"]/no_code_stats["total"]*100:.1f}%')
print(f'   Difference: {diff_acc:+.1f}%')

print()
print('='*80)
print('CONCLUSION:')
print('='*80)

if diff_acc > 2:
    print('=> Code verification HELPS (+{:.1f}%)'.format(diff_acc))
elif diff_acc < -2:
    print('=> Code verification HURTS ({:.1f}%)'.format(diff_acc))
else:
    print('=> Code verification is NEUTRAL ({:+.1f}%)'.format(diff_acc))

if diff_gen_rate > 0 and diff_vote_rate < 0:
    print('=> Code improves exploration BUT interferes with voting')
    print('=> Trade-off: more candidates vs harder selection')
elif diff_gen_rate > 0 and diff_vote_rate > 0:
    print('=> Code improves BOTH exploration and voting')
elif diff_gen_rate < 0 and diff_vote_rate < 0:
    print('=> Code hurts BOTH exploration and voting')
else:
    print('=> Mixed effects')
