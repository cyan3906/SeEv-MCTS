#!/usr/bin/env python3
"""Calculate accuracy for AIME24_25 experiments"""
import json
import re
from pathlib import Path

def extract_number(text):
    """Extract the final numerical answer from text"""
    if not text:
        return None
    text = str(text)

    # Remove LaTeX formatting
    text = text.replace('\\\\', '')
    text = text.replace('$', '')
    text = text.replace(',', '')

    # Look for "The answer is X" or "answer is X" pattern
    answer_pattern = r'(?:answer is|Answer is|ANSWER IS)\s*[:\s]*([0-9]+(?:\.[0-9]+)?)'
    match = re.search(answer_pattern, text, re.IGNORECASE)
    if match:
        try:
            return int(float(match.group(1)))
        except:
            pass

    # Find all numbers in the text
    numbers = re.findall(r'\b\d+\b', text)
    if numbers:
        return int(numbers[-1])

    return None

# Load V5.2 results
v52_file = Path("newoutputs/desc=agent框架/data=aime24_25/llm=qwen30b/prompt_method=mctsv8_vpw_v5_2/generation.json")
v52_data = json.loads(v52_file.read_text(encoding='utf-8'))

# Load V5.5 results
v55_file = Path("newoutputs/desc=agent框架/data=aime24_25/llm=qwen30b/prompt_method=mctsv8_vpw_v5_5/generation.json")
v55_data = json.loads(v55_file.read_text(encoding='utf-8'))

print("=" * 70)
print("📊 AIME24_25 实验结果分析")
print("=" * 70)
print()

# Analyze V5.2
v52_correct = 0
v52_total = 0
v52_details = []

for qid, record in v52_data.items():
    v52_total += 1
    gold = extract_number(record.get('answer'))
    pred = extract_number(record.get('response'))

    is_correct = pred is not None and gold is not None and pred == gold
    if is_correct:
        v52_correct += 1

    v52_details.append({
        'id': qid,
        'gold': gold,
        'pred': pred,
        'correct': is_correct
    })

# Analyze V5.5
v55_correct = 0
v55_total = 0
v55_details = []

for qid, record in v55_data.items():
    v55_total += 1
    gold = extract_number(record.get('answer'))
    pred = extract_number(record.get('response'))

    is_correct = pred is not None and gold is not None and pred == gold
    if is_correct:
        v55_correct += 1

    v55_details.append({
        'id': qid,
        'gold': gold,
        'pred': pred,
        'correct': is_correct
    })

print(f"✅ V5.2 (mctsv8_vpw_v5_2)")
print(f"   正确: {v52_correct}/{v52_total}")
print(f"   准确率: {v52_correct/v52_total*100:.2f}%")
print()

print(f"✅ V5.5 (mctsv8_vpw_v5_5)")
print(f"   正确: {v55_correct}/{v55_total}")
print(f"   准确率: {v55_correct/v55_total*100:.2f}%")
print()

print(f"📈 对比")
diff = v55_correct - v52_correct
print(f"   V5.5 vs V5.2: {diff:+d} 题")
print(f"   相对提升: {diff/v52_total*100:+.2f}%")
print()

# Find problems where results differ
v52_map = {d['id']: d for d in v52_details}
v55_map = {d['id']: d for d in v55_details}

v55_better = []  # V5.5 correct, V5.2 wrong
v52_better = []  # V5.2 correct, V5.5 wrong

for qid in v52_map:
    if v52_map[qid]['correct'] and not v55_map[qid]['correct']:
        v52_better.append(qid)
    elif not v52_map[qid]['correct'] and v55_map[qid]['correct']:
        v55_better.append(qid)

if v55_better or v52_better:
    print(f"🔄 差异分析")
    print(f"   V5.5 修正 (V5.2错误): {len(v55_better)} 题 - {v55_better[:10]}")
    print(f"   V5.2 更优 (V5.5错误): {len(v52_better)} 题 - {v52_better[:10]}")
    print()

print("=" * 70)
print(f"💾 详细结果已保存在 generation.json 文件中")
print(f"🌲 每题的 rollout 详情保存在 tree_results/ 目录")
print("=" * 70)
