import re

def normalize_answer(s):
    """Normalize answer for comparison."""
    if s is None:
        return None
    # Remove LaTeX formatting
    s = str(s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\,", "", s)
    s = re.sub(r"\\ ", " ", s)
    # Remove whitespace, dollar signs, braces
    s = s.replace("$", "").replace(" ", "").replace(",", "")
    s = s.replace("\\", "").replace("{", "").replace("}", "")
    return s.strip().lower()

# 测试问题案例
test_cases = [
    ('6 - 5i', 'w=6.0000000000+-5.0000000000j', 'Complex number format'),
    ('x=5', '5 and 1', 'Extra answer'),
    ('1,-2', '2, 1', 'Different order/values'),
    ('\\frac{3}{56}', '$ p(8) = \\frac{q(8) + 8}{63} $', 'Expression vs value'),
]

print('Normalize function test:')
print('='*100)
for gold, pred, desc in test_cases:
    gold_norm = normalize_answer(gold)
    pred_norm = normalize_answer(pred)
    match = gold_norm == pred_norm
    print(f'\nCase: {desc}')
    print(f'  Gold: {gold:50s} -> {gold_norm}')
    print(f'  Pred: {pred:50s} -> {pred_norm}')
    print(f'  Match: {match}')
    print('-'*100)
