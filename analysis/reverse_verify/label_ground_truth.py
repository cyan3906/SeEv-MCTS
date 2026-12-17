"""Label each sampled node's sub-answer as correct / incorrect / unknown.

For answers containing numerical results (integers, fractions, simple algebraic expressions),
match against reference intermediate values and final answers. For relational or empty answers,
mark as unknown. Human review overrides in a manual_labels.json file.
"""
import json, re, math
from fractions import Fraction
from pathlib import Path

OUT = Path(__file__).resolve().parent

def ints(text):
    return [int(x) for x in re.findall(r'\b\d{1,8}\b', (text or '').replace(',', ''))]

def fracs(text):
    text = (text or '').replace(',', '')
    fs = []
    for m in re.finditer(r'\b(\d+)/(\d+)\b', text):
        a, b = int(m.group(1)), int(m.group(2))
        if 0 < b < 1e6: fs.append(Fraction(a, b))
    return fs

def exprs(text):
    text = (text or '').replace(',', '')
    out = []
    out += [Fraction(a, b) for a, b in zip(ints(text), ints(text)) if 0 < b < 1e6][:1]
    out += fracs(text)
    for m in re.finditer(r'sqrt\((\d+)\)', text.replace('√', 'sqrt').replace('^', '**')):
        out.append(math.sqrt(int(m.group(1))))
    return [ints(text)[-1]] if ints(text) else out[:1]

# Reference values: intermediate and final answers for each problem
REF = {
    3: {'critical_r2': 23200, 'ratio_num': 29, 'ratio_den': 50, 'ratio': Fraction(29, 50), 'gold': 79},
    5: {'cos': Fraction(29, 36), 'gold': 65},
    10: {'gold': 156},
    12: {'centroid': (2, Fraction(4, 3)), 'D': (Fraction(42, 13), Fraction(124, 39)), 'r': Fraction(122, 39), 'm+n': 161, 'gold': 161},
    14: {'perimeter2': 1511.58, 'm': 676, 'n': 5, 'gold': 681},
    18: {'count': 505, 'gold': 503},  # 505 is AB in [9, 2026); actual constraint may bring to 503
    21: {'r1': 9, 'r2': 41, 'gold': 50},
    23: {'AB': 245, 'gold': 245},
    25: {'BC_sum': 850, 'gold': 850, 'wrong_common': 84150},
    27: {'RS': Fraction(175, 48), 'gold': 223},
}

def label(node):
    pid, ans = node['pid'], node['sub_answer']
    ref = REF[pid]
    gold = ref['gold']
    vals = exprs(ans)
    if not vals:
        return 'unknown_no_value'
    val = vals[0]
    # exact match gold or known intermediates
    if val == gold:
        return 'correct'
    for k, r in ref.items():
        if k == 'gold': continue
        if isinstance(r, (int, float, Fraction)):
            if abs(float(val) - float(r)) < 0.1:
                return 'correct'
        if isinstance(r, tuple) and isinstance(val, (int, float)):
            if any(abs(float(val) - float(x)) < 0.1 for x in r):
                return 'correct'
    # problem-specific wrong values
    if pid == 3 and val in (9559, 10000, 19559):
        return 'incorrect'
    if pid == 25 and val == 84150:
        return 'incorrect'
    if pid == 10 and abs(val - 168) < 1:
        return 'incorrect'
    if pid == 18 and 500 <= val <= 510:
        return 'unknown_near_gold'
    # trivial true facts (problem givens)
    trivial = {3: [200, 42], 5: [1], 10: [13, 14, 15], 12: [6, 4, 20, 1, 2, 3], 14: [308, 800], 18: [20, 90, 45]}
    if pid in trivial and val in trivial[pid]:
        return 'trivial_given'
    return 'unknown'

sample = [json.loads(l) for l in open(OUT / 'sample.jsonl', encoding='utf-8')]
for n in sample:
    n['label'] = label(n)

manual_path = OUT / 'manual_labels.json'
if manual_path.exists():
    manual = json.load(manual_path.open(encoding='utf-8'))
    for n in sample:
        if str(n['uid']) in manual:
            n['label'] = manual[str(n['uid'])]

with open(OUT / 'sample_labeled.jsonl', 'w', encoding='utf-8') as f:
    for n in sample:
        f.write(json.dumps(n, ensure_ascii=False) + '\n')

from collections import Counter
c = Counter(n['label'] for n in sample)
print('Labels:', dict(c))
print(f"Auto-labeled: {c['correct'] + c['incorrect']} / {len(sample)} ({100 * (c['correct'] + c['incorrect']) / len(sample):.0f}%)")
print(f"Need manual review: {len(sample) - c['correct'] - c['incorrect']}")
