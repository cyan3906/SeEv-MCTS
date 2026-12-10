#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试 Self-Consistency 和 Best-of-N 方法在 AIME2026 数据集上的运行

Usage:
    python test_sc_bon_aime2026.py --method self_consistency --n 3
    python test_sc_bon_aime2026.py --method best_of_n --n 3
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

# 设置控制台输出编码为 UTF-8
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 添加项目路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 导入模型
from mllms.base_models import Model

# 导入方法
from prompt_methods.self_consistency import self_consistency_forward
from prompt_methods.best_of_n import best_of_n_forward

# 导入工具
from tools.color_print import *
from utils.extract_answer import extract_answer_from_text

def load_aime2026_data(limit=None):
    """加载 AIME2026 数据"""
    data_file = os.path.join(project_root, "data", "AIME2026", "aime2026.jsonl")

    problems = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                problems.append(json.loads(line))

    if limit:
        problems = problems[:limit]

    return problems

def create_model_config():
    """创建模型配置"""
    # 读取 .env 文件
    env_file = os.path.join(project_root, ".env")

    # 创建一个简化的配置对象
    class SimpleConfig:
        def __init__(self):
            self.llm = type('obj', (object,), {
                'name': 'qwen30b',
                'temperature': 0.7,
                'max_tokens': 4096,
                'top_p': 1.0,
            })()

    # 读取环境变量
    if os.path.exists(env_file):
        with open(env_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    if key == "QWEN30B_API_KEY":
                        os.environ["OPENAI_API_KEY"] = value
                    elif key == "QWEN30B_API_URL":
                        if '/chat/completions' in value:
                            base_url = value.replace('/chat/completions', '')
                        else:
                            base_url = value
                        os.environ["OPENAI_API_BASE"] = base_url
                    elif key == "QWEN30B_MODEL":
                        SimpleConfig.llm.name = value

    return SimpleConfig()

def test_method(method_name, problems, n_samples=5, temperature=0.7, num_problems=3):
    """测试一个方法"""

    printgreen(f"\n{'='*80}")
    printgreen(f"Testing {method_name.upper()} on AIME2026")
    printgreen(f"{'='*80}\n")

    print(f"Configuration:")
    print(f"  Method: {method_name}")
    print(f"  N samples: {n_samples}")
    print(f"  Temperature: {temperature}")
    print(f"  Test problems: {num_problems}")
    print()

    # 创建模型
    cfg = create_model_config()
    model = Model(cfg)

    # 选择方法
    if method_name == "self_consistency":
        forward_func = self_consistency_forward
    elif method_name == "best_of_n":
        forward_func = best_of_n_forward
    else:
        raise ValueError(f"Unknown method: {method_name}")

    results = []

    for idx, problem_data in enumerate(problems[:num_problems]):
        problem_id = problem_data['id']
        problem = problem_data['problem']
        expected_answer = problem_data['answer']

        printblue(f"\n{'='*80}")
        printblue(f"Problem {idx+1}/{num_problems} (ID: {problem_id})")
        printblue(f"{'='*80}")
        print(f"\nProblem: {problem[:200]}..." if len(problem) > 200 else f"\nProblem: {problem}")
        print(f"Expected Answer: {expected_answer}")
        print()

        start_time = time.time()

        try:
            # 调用方法
            result = forward_func(
                query=problem,
                img_path="",  # AIME 问题通常没有图片
                model=model,
                n=n_samples,
                temperature=temperature
            )

            elapsed_time = time.time() - start_time

            # 提取答案
            predicted_answer = result.get('response', '')

            # 尝试从答案中提取数字
            try:
                # 简单的答案提取
                predicted_num = None
                answer_str = str(predicted_answer).strip()

                # 尝试直接转换为数字
                try:
                    predicted_num = float(answer_str)
                    if predicted_num == int(predicted_num):
                        predicted_num = int(predicted_num)
                except:
                    # 尝试从文本中提取数字
                    import re
                    numbers = re.findall(r'\d+', answer_str)
                    if numbers:
                        predicted_num = int(numbers[-1])  # 取最后一个数字

                is_correct = (predicted_num == expected_answer)
            except:
                is_correct = False
                predicted_num = predicted_answer

            printgreen(f"\n✓ Completed in {elapsed_time:.2f}s")
            print(f"Predicted Answer: {predicted_num}")
            print(f"Correct: {'✓ YES' if is_correct else '✗ NO'}")

            # 打印方法特定的信息
            if method_name == "self_consistency":
                print(f"Consistency Rate: {result.get('consistency_rate', 0):.2%}")
                print(f"Vote Counts: {result.get('vote_counts', {})}")
            elif method_name == "best_of_n":
                print(f"Best Score: {result.get('best_score', 0):.3f}")
                print(f"All Scores: {result.get('all_scores', [])}")

            results.append({
                'problem_id': problem_id,
                'problem': problem,
                'expected_answer': expected_answer,
                'predicted_answer': predicted_num,
                'is_correct': is_correct,
                'time_seconds': elapsed_time,
                'full_result': result
            })

        except Exception as e:
            elapsed_time = time.time() - start_time
            printerror(f"\n✗ Error after {elapsed_time:.2f}s: {str(e)}")
            import traceback
            traceback.print_exc()

            results.append({
                'problem_id': problem_id,
                'problem': problem,
                'expected_answer': expected_answer,
                'predicted_answer': None,
                'is_correct': False,
                'time_seconds': elapsed_time,
                'error': str(e)
            })

    # 统计结果
    printgreen(f"\n{'='*80}")
    printgreen(f"Summary")
    printgreen(f"{'='*80}\n")

    correct_count = sum(1 for r in results if r['is_correct'])
    total_time = sum(r['time_seconds'] for r in results)

    print(f"Method: {method_name}")
    print(f"Correct: {correct_count}/{len(results)} ({correct_count/len(results)*100:.1f}%)")
    print(f"Total Time: {total_time:.2f}s")
    print(f"Avg Time per Problem: {total_time/len(results):.2f}s")
    print()

    return results

def save_results(results, method_name, n_samples):
    """保存结果"""
    output_dir = os.path.join("newoutputs", f"test_{method_name}_n{n_samples}")
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, "results.json")

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    printgreen(f"\nResults saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Test Self-Consistency and Best-of-N on AIME2026')
    parser.add_argument('--method', type=str, required=True,
                        choices=['self_consistency', 'best_of_n'],
                        help='Method to test')
    parser.add_argument('--n', type=int, default=5,
                        help='Number of samples/candidates')
    parser.add_argument('--temperature', type=float, default=0.7,
                        help='Sampling temperature')
    parser.add_argument('--num_problems', type=int, default=3,
                        help='Number of problems to test')
    parser.add_argument('--save', action='store_true',
                        help='Save results to file')

    args = parser.parse_args()

    # 加载数据
    print("Loading AIME2026 data...")
    problems = load_aime2026_data()
    print(f"Loaded {len(problems)} problems")

    # 测试方法
    results = test_method(
        method_name=args.method,
        problems=problems,
        n_samples=args.n,
        temperature=args.temperature,
        num_problems=args.num_problems
    )

    # 保存结果
    if args.save:
        save_results(results, args.method, args.n)

    printgreen("\nTest completed!")

if __name__ == "__main__":
    main()
