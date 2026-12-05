import json
import sys
sys.path.insert(0, 'prompt_methods/mctsv8_vpw_v5_4')
from format_converter import MathFormatConverter

converter = MathFormatConverter()

# 读取现有结果
with open('newoutputs/math500_level5_vpw_v5_4_qwen30b/results.jsonl', 'r', encoding='utf-8') as f:
    results = [json.loads(line) for line in f if line.strip()]

# 重新评估：对每个pred应用格式转换，然后重新比较
def normalize(s):
    if not s:
        return ''
    s = str(s).lower().replace(' ', '').replace('$', '')
    s = s.replace('\\', '')
    return s

original_correct = 0
improved_correct = 0
conversions = []

for r in results:
    if r.get('error'):
        continue

    gold = r.get('gold', '')
    pred = r.get('pred', '')

    # 原始评估
    original_match = r.get('correct', False)
    if original_match:
        original_correct += 1

    # 改进评估：先转换pred格式
    pred_converted = converter.convert(str(pred))

    # 重新比较
    gold_norm = normalize(gold)
    pred_norm = normalize(pred_converted)

    improved_match = (gold_norm == pred_norm)
    if improved_match:
        improved_correct += 1

    # 记录改进的案例
    if not original_match and improved_match:
        conversions.append({
            'id': r['id'],
            'gold': gold,
            'pred_original': pred,
            'pred_converted': pred_converted
        })

total = len([r for r in results if not r.get('error')])

print('='*80)
print('Re-evaluation Results (with improved format converter)')
print('='*80)
print(f'Total problems: {total}')
print(f'Original correct: {original_correct} ({original_correct/total*100:.2f}%)')
print(f'Improved correct: {improved_correct} ({improved_correct/total*100:.2f}%)')
print(f'Improvement: +{improved_correct - original_correct} ({(improved_correct - original_correct)/total*100:+.2f}%)')
print()

if conversions:
    print(f'Cases fixed by format conversion ({len(conversions)} cases):')
    for i, c in enumerate(conversions[:10], 1):
        print(f'\n{i}. {c["id"]}')
        print(f'   Gold: {c["gold"][:60]}')
        print(f'   Original: {c["pred_original"][:60]}')
        print(f'   Converted: {c["pred_converted"][:60]}')
else:
    print('No cases improved by format conversion.')
