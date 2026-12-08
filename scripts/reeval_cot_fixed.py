"""Re-evaluate CoT results with fixed answer extraction."""
import json
import re
from pathlib import Path

def normalize_answer(s):
    if s is None:
        return None
    s = str(s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\,", "", s)
    s = re.sub(r"\\ ", " ", s)
    s = s.replace("$", "").replace(" ", "").replace(",", "")
    s = s.replace("\\", "").replace("{", "").replace("}", "")
    return s.strip().lower()

def extract_answer_fixed(response_text):
    """Fixed answer extraction - prioritize \\boxed{}."""
    if not response_text:
        return None

    # Priority 1: boxed
    boxed_matches = re.findall(r"\\boxed\{([^}]+)\}", response_text)
    if boxed_matches:
        return boxed_matches[-1].strip()

    # Priority 2: ####
    hash_match = re.search(r"####\s*(.+)", response_text)
    if hash_match:
        return hash_match.group(1).strip()

    # Priority 3: final answer in last 500 chars
    text_end = response_text[-500:] if len(response_text) > 500 else response_text
    for pattern in [r"final answer[\s:]*(?:is[\s:]*)?[\$]?([^\n\.]+)",
                    r"answer[\s:]*(?:is[\s:]*)?[\$]?([^\n\.]+)"]:
        matches = re.findall(pattern, text_end, re.IGNORECASE)
        if matches:
            return matches[-1].strip()

    return response_text.strip()[-200:]

# Read results
results_file = Path("d:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev/newoutputs/math500_level5_cot_deepseek/results.jsonl")
results = []
with open(results_file, encoding='utf-8') as f:
    for line in f:
        if line.strip():
            results.append(json.loads(line))

# Re-evaluate
correct_old = 0
correct_new = 0
changed_samples = []

for r in results:
    full_cot = r.get('full_cot', '')

    # Old answer
    pred_old = r.get('pred')

    # New extraction
    pred_new = extract_answer_fixed(full_cot)

    # Normalize
    pred_old_norm = normalize_answer(pred_old)
    pred_new_norm = normalize_answer(pred_new)
    gold_norm = normalize_answer(r['gold'])

    old_correct = (pred_old_norm == gold_norm)
    new_correct = (pred_new_norm == gold_norm)

    if old_correct:
        correct_old += 1
    if new_correct:
        correct_new += 1

    # Track changes
    if old_correct != new_correct:
        changed_samples.append({
            'id': r['id'],
            'gold': r['gold'],
            'old_pred': pred_old,
            'new_pred': pred_new,
            'old_correct': old_correct,
            'new_correct': new_correct
        })

total = len(results)
print('='*70)
print('CoT 答案提取修复效果')
print('='*70)
print(f'总题数: {total}')
print(f'旧提取方法正确: {correct_old}/{total} = {100*correct_old/total:.1f}%')
print(f'新提取方法正确: {correct_new}/{total} = {100*correct_new/total:.1f}%')
print(f'提升: +{correct_new - correct_old} 题 (+{100*(correct_new - correct_old)/total:.1f}%)')
print('='*70)
print()

if changed_samples:
    print(f'变化的样例数: {len(changed_samples)}')
    print()
    print('前 10 个变化样例:')
    for i, s in enumerate(changed_samples[:10], 1):
        status = "错->对" if s['new_correct'] else "对->错"
        print(f"{i}. [{status}] {s['id']}")
        print(f"   Gold: {s['gold']}")
        print(f"   Old: {s['old_pred'][:50]}...")
        print(f"   New: {s['new_pred'][:50]}...")
        print()
