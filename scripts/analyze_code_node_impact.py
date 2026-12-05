"""
分析代码节点对 MCTS 探索的影响
检查：
1. 代码候选是否产生了错误答案
2. 错误的代码候选是否获得了高分
3. 错误的代码候选是否导致了错误的探索方向
"""

import pickle
import json
import re
import sys
from pathlib import Path
from collections import defaultdict

# 添加项目根目录到 Python 路径，以便正确导入 prompt_methods
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def extract_answer(text):
    """从答案文本中提取数值"""
    if not isinstance(text, str):
        return None

    # 尝试从 "Computed with Python: X" 中提取
    code_match = re.search(r'Computed with Python:\s*([^\.\n]+)', text)
    if code_match:
        result = code_match.group(1).strip()
        # 尝试提取数字
        numbers = re.findall(r'-?\d+(?:\.\d+)?', result)
        if numbers:
            return numbers[0]

    # 尝试 \boxed{}
    boxed = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed:
        return boxed.group(1).strip()

    # 尝试 "answer is X"
    answer_match = re.search(r'answer\s+is\s+([^\.\n]+)', text, re.IGNORECASE)
    if answer_match:
        return answer_match.group(1).strip()

    return None


def analyze_tree(tree_path, gold_answer):
    """分析单个题目的树"""

    with open(tree_path, 'rb') as f:
        root = pickle.load(f)

    result = {
        'total_nodes': 0,
        'code_nodes': 0,
        'normal_nodes': 0,
        'code_correct': 0,
        'code_wrong': 0,
        'normal_correct': 0,
        'normal_wrong': 0,
        'high_score_code_wrong': [],  # 高分但错误的代码节点
        'low_score_normal_correct': [],  # 低分但正确的普通节点
        'exploration_path': [],  # MCTS 主要探索路径
    }

    def walk(node, depth=0, path_info=None):
        result['total_nodes'] += 1

        node_type = getattr(node, 'generation_source', 'normal')
        is_code = (node_type == 'code')

        # 获取节点答案
        answer = node.sub_answers[-1] if node.sub_answers else None
        extracted = extract_answer(answer) if answer else None

        # 判断正确性
        is_correct = False
        if extracted and gold_answer:
            try:
                # 尝试数值比较
                is_correct = (float(extracted) == float(gold_answer))
            except:
                # 字符串比较
                is_correct = (str(extracted).strip() == str(gold_answer).strip())

        # 获取分数
        score = None
        if hasattr(node, 'reward'):
            score = float(node.reward)
        elif hasattr(node, '_r0'):
            score = float(node._r0)
        elif hasattr(node, 'r0'):
            score = float(node.r0)

        # 统计
        if is_code:
            result['code_nodes'] += 1
            if is_correct:
                result['code_correct'] += 1
            else:
                result['code_wrong'] += 1
                # 检查是否高分但错误
                if score and score > 0.7:
                    result['high_score_code_wrong'].append({
                        'depth': depth,
                        'score': score,
                        'answer': answer[:100] if answer else None,
                        'extracted': extracted,
                        'gold': gold_answer,
                    })
        else:
            result['normal_nodes'] += 1
            if is_correct:
                result['normal_correct'] += 1
                # 检查是否低分但正确
                if score and score < 0.5:
                    result['low_score_normal_correct'].append({
                        'depth': depth,
                        'score': score,
                        'answer': answer[:100] if answer else None,
                        'extracted': extracted,
                    })
            else:
                result['normal_wrong'] += 1

        # 递归遍历子节点
        if hasattr(node, 'children') and node.children:
            for child in node.children:
                walk(child, depth + 1)

    walk(root)
    return result


def main():
    import sys

    if len(sys.argv) < 2:
        print("用法: python analyze_code_node_impact.py <results.jsonl>")
        print("示例: python analyze_code_node_impact.py newoutputs/math500_level5_vpw_v5_2_wrong60_qwen30b/results.jsonl")
        sys.exit(1)

    results_path = Path(sys.argv[1])
    trees_dir = results_path.parent / "trees"

    if not trees_dir.exists():
        print(f"错误: 树目录不存在: {trees_dir}")
        sys.exit(1)

    # 读取结果
    results = []
    with open(results_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))

    print(f"找到 {len(results)} 个题目")
    print("=" * 70)

    # 分析每个题目
    all_stats = {
        'total': 0,
        'code_caused_error': 0,  # 代码导致错误的题目数
        'code_helped': 0,  # 代码有帮助的题目数
        'no_code_impact': 0,  # 代码无影响的题目数
    }

    problem_analyses = []

    for item in results:
        problem_id = item['id']
        gold = item.get('gold')

        # 查找对应的树文件
        tree_file = trees_dir / f"{problem_id}.pkl"

        if not tree_file.exists():
            print(f"跳过 {problem_id}: 没有树文件")
            continue

        all_stats['total'] += 1

        try:
            analysis = analyze_tree(tree_file, gold)
            analysis['problem_id'] = problem_id
            analysis['gold'] = gold
            analysis['correct'] = item.get('correct', False)

            problem_analyses.append(analysis)

            # 判断代码节点的影响
            if len(analysis['high_score_code_wrong']) > 0:
                all_stats['code_caused_error'] += 1
                impact = "[X] Code caused error exploration"
            elif analysis['code_correct'] > 0 and not analysis['correct']:
                all_stats['code_helped'] += 1
                impact = "[+] Code helped but still failed"
            else:
                all_stats['no_code_impact'] += 0
                impact = "[-] No obvious code impact"

            # 打印摘要
            print(f"\n{problem_id}:")
            print(f"  总节点: {analysis['total_nodes']}, "
                  f"代码节点: {analysis['code_nodes']} ({analysis['code_nodes']/analysis['total_nodes']*100:.1f}%)")
            print(f"  代码正确: {analysis['code_correct']}, "
                  f"代码错误: {analysis['code_wrong']}")
            print(f"  普通正确: {analysis['normal_correct']}, "
                  f"普通错误: {analysis['normal_wrong']}")
            print(f"  高分错误代码节点: {len(analysis['high_score_code_wrong'])}")
            print(f"  影响: {impact}")

            # 显示高分错误代码节点的详情
            if len(analysis['high_score_code_wrong']) > 0:
                print(f"  ⚠️ 高分但错误的代码节点:")
                for node in analysis['high_score_code_wrong'][:3]:
                    print(f"    - Depth {node['depth']}, Score {node['score']:.3f}")
                    print(f"      提取答案: {node['extracted']}, 正确答案: {node['gold']}")

        except Exception as e:
            print(f"分析 {problem_id} 时出错: {e}")

    # 总结
    print("\n" + "=" * 70)
    print("总体统计:")
    print(f"  分析题目数: {all_stats['total']}")
    print(f"  代码导致错误: {all_stats['code_caused_error']} "
          f"({all_stats['code_caused_error']/all_stats['total']*100:.1f}%)")
    print(f"  代码有帮助: {all_stats['code_helped']} "
          f"({all_stats['code_helped']/all_stats['total']*100:.1f}%)")
    print(f"  代码无明显影响: {all_stats['no_code_impact']} "
          f"({all_stats['no_code_impact']/all_stats['total']*100:.1f}%)")

    # 代码节点的整体统计
    total_code = sum(a['code_nodes'] for a in problem_analyses)
    total_nodes = sum(a['total_nodes'] for a in problem_analyses)
    code_correct_total = sum(a['code_correct'] for a in problem_analyses)
    code_wrong_total = sum(a['code_wrong'] for a in problem_analyses)

    if total_nodes > 0:
        print(f"\n代码节点整体:")
        print(f"  代码节点占比: {total_code}/{total_nodes} ({total_code/total_nodes*100:.1f}%)")
        if total_code > 0:
            print(f"  代码正确率: {code_correct_total}/{total_code} "
                  f"({code_correct_total/total_code*100:.1f}%)")
            print(f"  代码错误率: {code_wrong_total}/{total_code} "
                  f"({code_wrong_total/total_code*100:.1f}%)")
    else:
        print(f"\n警告: 没有成功分析任何节点数据")



if __name__ == "__main__":
    main()
