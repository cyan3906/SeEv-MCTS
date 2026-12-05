import json
import re
from fractions import Fraction

def normalize_basic(s):
    """基础normalize：去除格式但保留语义"""
    if s is None:
        return None
    s = str(s).lower()
    # 去除LaTeX命令
    s = re.sub(r'\\text\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\,', '', s)
    s = re.sub(r'\\ ', ' ', s)
    # 去除空格和$符号
    s = s.replace('$', '').replace(' ', '')
    s = s.replace('\\', '')
    return s.strip()

def extract_number(s):
    """提取数值（整数、小数）"""
    if s is None:
        return None
    # 尝试提取最后一个数字
    matches = re.findall(r'-?\d+\.?\d*', str(s))
    return matches[-1] if matches else None

def normalize_complex(s):
    """规范化复数格式"""
    if s is None:
        return None
    s = str(s).lower()
    # Python格式：j -> i
    s = s.replace('j', 'i')
    # 去除变量赋值
    if '=' in s:
        s = s.split('=')[-1]
    # 去除多余的0
    s = re.sub(r'(\d+)\.0+(?![0-9])', r'\1', s)
    # 标准化 +- 为 -
    s = s.replace('+-', '-')
    # 去除空格
    s = s.replace(' ', '')
    return s

def are_equivalent(gold, pred):
    """判断两个答案是否等价"""
    if gold is None or pred is None:
        return False

    gold_str = str(gold)
    pred_str = str(pred)

    # 1. 基础normalize比较
    gold_norm = normalize_basic(gold_str)
    pred_norm = normalize_basic(pred_str)

    if gold_norm == pred_norm:
        return True

    # 2. 复数格式比较
    gold_complex = normalize_complex(gold_str)
    pred_complex = normalize_complex(pred_str)

    if gold_complex and pred_complex:
        # 提取实部和虚部
        gold_real = re.findall(r'-?\d+\.?\d*', gold_complex.split('i')[0] if 'i' in gold_complex else gold_complex)
        pred_real = re.findall(r'-?\d+\.?\d*', pred_complex.split('i')[0] if 'i' in pred_complex else pred_complex)

        if gold_real and pred_real:
            try:
                if abs(float(gold_real[-1]) - float(pred_real[-1])) < 0.01:
                    # 检查虚部
                    gold_imag = gold_complex.split('i')[0] if 'i' in gold_complex else ''
                    pred_imag = pred_complex.split('i')[0] if 'i' in pred_complex else ''
                    if gold_imag and pred_imag:
                        gold_imag_num = re.findall(r'-?\d+\.?\d*', gold_imag)
                        pred_imag_num = re.findall(r'-?\d+\.?\d*', pred_imag)
                        if gold_imag_num and pred_imag_num:
                            if abs(float(gold_imag_num[-1]) - float(pred_imag_num[-1])) < 0.01:
                                return True
            except:
                pass

    # 3. 数值比较（处理小数vs分数）
    gold_num = extract_number(gold_str)
    pred_num = extract_number(pred_str)

    if gold_num and pred_num:
        try:
            # 转换为浮点数比较
            gold_float = float(gold_num)
            pred_float = float(pred_num)
            if abs(gold_float - pred_float) < 0.01:
                return True
        except:
            pass

    # 4. 分数比较
    try:
        # 尝试解析分数格式
        if 'frac' in gold_norm and 'frac' in pred_norm:
            gold_nums = re.findall(r'\d+', gold_norm)
            pred_nums = re.findall(r'\d+', pred_norm)
            if len(gold_nums) >= 2 and len(pred_nums) >= 2:
                gold_frac = Fraction(int(gold_nums[0]), int(gold_nums[1]))
                pred_frac = Fraction(int(pred_nums[0]), int(pred_nums[1]))
                if abs(float(gold_frac) - float(pred_frac)) < 0.01:
                    return True
    except:
        pass

    # 5. 包含关系（gold在pred中）
    if gold_norm in pred_norm:
        return True

    return False

# 读取结果
import sys
input_file = sys.argv[1] if len(sys.argv) > 1 else 'newoutputs/math500_level5_vpw_v5_4_qwen30b/results.jsonl'

with open(input_file, 'r', encoding='utf-8') as f:
    results = [json.loads(line) for line in f if line.strip()]

print(f'Evaluating: {input_file}')
print(f'Total problems: {len(results)}')
print(f'Official correct: {sum(1 for r in results if r.get("correct"))}')
print()

# 重新评估
re_eval_correct = 0
re_eval_wrong = 0
mismatches = []

print('Re-evaluating each problem:')
print('='*130)

for i, r in enumerate(results, 1):
    gold = r.get('gold')
    pred = r.get('pred')
    official_correct = r.get('correct')

    # 重新评估
    re_eval = are_equivalent(gold, pred)

    if re_eval:
        re_eval_correct += 1
    else:
        re_eval_wrong += 1

    # 检查是否有差异
    if official_correct != re_eval:
        mismatches.append({
            'id': r.get('id'),
            'gold': gold,
            'pred': pred,
            'official': official_correct,
            'reeval': re_eval
        })

    symbol = 'OK' if re_eval else 'XX'
    mismatch = ' <-- MISMATCH' if official_correct != re_eval else ''

    pred_str = str(pred)[:50] if pred else 'None'
    gold_str = str(gold)[:30] if gold else 'None'

    print(f'{i:3d}. [{symbol}] {r.get("id", "unknown"):45s} Gold: {gold_str:30s} | Pred: {pred_str:50s}{mismatch}')

print('='*130)
print(f'\nSummary:')
print(f'  Official accuracy: {sum(1 for r in results if r.get("correct"))}/{len(results)} = {sum(1 for r in results if r.get("correct"))/len(results)*100:.2f}%')
print(f'  Re-eval accuracy:  {re_eval_correct}/{len(results)} = {re_eval_correct/len(results)*100:.2f}%')
print(f'  Difference: {re_eval_correct - sum(1 for r in results if r.get("correct"))} problems')
print(f'  Mismatches: {len(mismatches)}')

if mismatches:
    print(f'\n{"="*130}')
    print(f'Mismatch details ({len(mismatches)} cases):')
    print(f'{"="*130}')
    for idx, issue in enumerate(mismatches, 1):
        print(f'\n{idx}. ID: {issue["id"]}')
        print(f'   Gold: {issue["gold"]}')
        print(f'   Pred: {issue["pred"]}')
        print(f'   Official: {issue["official"]} | Re-eval: {issue["reeval"]}')
        if issue["reeval"] and not issue["official"]:
            print(f'   --> Should be CORRECT!')
        elif not issue["reeval"] and issue["official"]:
            print(f'   --> Should be WRONG!')
