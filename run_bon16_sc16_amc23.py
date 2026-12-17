#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Best-of-N@16 和 Self-Consistency@maj16 实验 - AMC2023

配置:
- Best-of-N@16: 生成16个候选，验证后选最佳
- Self-Consistency@maj16: 生成16条推理路径，多数投票
- 温度: 0.7（统一）
- 题目并行度: 6
- 串行执行两个实验
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# 设置环境变量
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from mllms.qwen30b_model import Qwen30B_Model
from prompt_methods.best_of_n import best_of_n_forward
from prompt_methods.self_consistency import self_consistency_forward
from prompt_methods.usage_utils import aggregate_usage, aggregate_diagnostics

# 线程安全的打印
print_lock = threading.Lock()

def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs)

def create_model():
    """创建Qwen30B模型"""
    class SimpleLLMConfig:
        def __init__(self):
            self.name = 'qwen30b'
            self.temperature = 0.7
            self.max_output_len = 4096
            self.top_p = 1.0
            self.max_concurrency = 6
            self.max_workers = 6
            self.timeout = 90
            self.retries = 10
            self.max_rps = 0
            self.rate_limit_retries = 8

    # 加载.env配置
    env_file = os.path.join(project_root, ".env")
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

    return Qwen30B_Model(SimpleLLMConfig())

def load_amc23_data():
    """加载AMC2023数据"""
    data_file = os.path.join(project_root, "data", "amc23", "test.json")
    with open(data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def extract_answer_number(answer_text):
    """从答案中提取数字"""
    if not answer_text:
        return None
    answer_str = str(answer_text).strip()
    try:
        num = float(answer_str)
        return int(num) if num == int(num) else num
    except:
        pass
    numbers = re.findall(r'-?\d+\.?\d*', answer_str)
    if numbers:
        try:
            return float(numbers[-1])
        except:
            return None
    return None

def process_best_of_n(item, model, problem_idx, total_problems):
    """处理单个题目 - Best-of-N@16"""
    question_id = item['id']
    question = item['question']
    ground_truth = item['answer']

    safe_print(f"\n[BoN16 {problem_idx+1}/{total_problems}] 开始处理题目 ID: {question_id}")

    start_time = time.time()

    try:
        result = best_of_n_forward(
            query=question,
            img_path="",
            model=model,
            n=16,  # 16个候选
            temperature=0.7,
            max_workers=6,
            gold=str(ground_truth),
        )

        elapsed = time.time() - start_time
        predicted = extract_answer_number(result.get('response', ''))
        is_correct = False
        if predicted is not None and ground_truth is not None:
            is_correct = abs(predicted - ground_truth) < 1e-5

        status = "✓ 正确" if is_correct else "✗ 错误"
        safe_print(f"[BoN16 {problem_idx+1}/{total_problems}] ID {question_id}: {status} | "
                  f"预测={predicted}, 真实={ground_truth} | "
                  f"最佳分数={result.get('best_score', 0):.2f} | 耗时={elapsed:.1f}s")

        return {
            'id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'predicted': predicted,
            'correct': is_correct,
            'time_elapsed': elapsed,
            'best_score': result.get('best_score', 0),
            'all_scores': result.get('all_scores', []),
            'token_usage': result.get('token_usage'),
            'pass_at_n': result.get('pass_at_n'),
            'selected_correct': result.get('selected_correct'),
            'n_correct_candidates': result.get('n_correct_candidates'),
            'failure_reasons': result.get('failure_reasons', {}),
            'n_truncated_candidates': result.get('n_truncated_candidates'),
        }

    except Exception as e:
        safe_print(f"[BoN16 {problem_idx+1}/{total_problems}] ID {question_id}: 错误 - {str(e)}")
        return {
            'id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'predicted': None,
            'correct': False,
            'error': str(e)
        }

def process_self_consistency(item, model, problem_idx, total_problems):
    """处理单个题目 - Self-Consistency@16"""
    question_id = item['id']
    question = item['question']
    ground_truth = item['answer']

    safe_print(f"\n[SC16 {problem_idx+1}/{total_problems}] 开始处理题目 ID: {question_id}")

    start_time = time.time()

    try:
        result = self_consistency_forward(
            query=question,
            img_path="",
            model=model,
            n=16,  # 16条推理路径
            temperature=0.7,
            max_workers=6,
            gold=str(ground_truth),
        )

        elapsed = time.time() - start_time
        predicted = extract_answer_number(result.get('response', ''))
        is_correct = False
        if predicted is not None and ground_truth is not None:
            is_correct = abs(predicted - ground_truth) < 1e-5

        status = "✓ 正确" if is_correct else "✗ 错误"
        safe_print(f"[SC16 {problem_idx+1}/{total_problems}] ID {question_id}: {status} | "
                  f"预测={predicted}, 真实={ground_truth} | "
                  f"一致性={result.get('consistency_rate', 0):.0%} | 耗时={elapsed:.1f}s")

        return {
            'id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'predicted': predicted,
            'correct': is_correct,
            'time_elapsed': elapsed,
            'consistency_rate': result.get('consistency_rate', 0),
            'vote_counts': result.get('vote_counts', {}),
            'token_usage': result.get('token_usage'),
            'pass_at_n': result.get('pass_at_n'),
            'selected_correct': result.get('selected_correct'),
            'n_correct_candidates': result.get('n_correct_candidates'),
            'failure_reasons': result.get('failure_reasons', {}),
            'n_truncated_paths': result.get('n_truncated_paths'),
        }

    except Exception as e:
        safe_print(f"[SC16 {problem_idx+1}/{total_problems}] ID {question_id}: 错误 - {str(e)}")
        return {
            'id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'predicted': None,
            'correct': False,
            'error': str(e)
        }

def run_experiment(experiment_name, process_func, data, model, output_dir):
    """运行单个实验"""
    print("\n" + "=" * 80)
    print(f"{experiment_name} 实验 - AMC2023")
    print("=" * 80)
    print(f"配置:")
    print(f"  - 模型: Qwen30B")
    print(f"  - 温度: 0.7")
    print(f"  - 样本数: 16")
    print(f"  - 题目并行度: 6")
    print(f"  - 数据集: AMC2023 (40题)")
    print(f"  - 输出目录: {output_dir}")
    print("=" * 80)

    os.makedirs(output_dir, exist_ok=True)

    results = []
    correct = 0
    total_valid = 0

    start_time = time.time()

    # 并行处理，每次6个题目
    with ThreadPoolExecutor(max_workers=6) as executor:
        future_to_idx = {
            executor.submit(process_func, item, model, i, len(data)): i
            for i, item in enumerate(data)
        }

        for future in as_completed(future_to_idx):
            result = future.result()
            results.append(result)

            if result.get('predicted') is not None:
                total_valid += 1
                if result.get('correct', False):
                    correct += 1

            completed = len(results)
            current_acc = (correct / total_valid * 100) if total_valid > 0 else 0
            safe_print(f"\n--- 进度: {completed}/{len(data)} | "
                      f"当前准确率: {correct}/{total_valid} = {current_acc:.2f}% ---")

    # 按ID排序
    results.sort(key=lambda x: x['id'])

    # 计算总体统计
    total_time = time.time() - start_time
    accuracy = correct / total_valid if total_valid > 0 else 0

    # 汇总token使用情况
    token_summary = aggregate_usage(results)
    diagnostics = aggregate_diagnostics(results)

    # 保存结果
    results_file = os.path.join(output_dir, "results.json")
    output_data = {
        'experiment': experiment_name,
        'model': 'qwen30b',
        'dataset': 'AMC2023',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'configuration': {
            'n_samples': 16,
            'temperature': 0.7,
            'problem_parallelism': 6,
        },
        'summary': {
            'total_questions': len(data),
            'valid_predictions': total_valid,
            'correct': correct,
            'accuracy': accuracy,
            'total_time_seconds': total_time,
            'avg_time_per_problem': total_time / len(data),
        },
        'token_usage': token_summary,
        'diagnostics': diagnostics,
        'results': results
    }

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    # 保存摘要
    summary_file = os.path.join(output_dir, "summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write(f"{experiment_name} Experiment on AMC2023\n")
        f.write("=" * 70 + "\n")
        f.write(f"Model: Qwen30B\n")
        f.write(f"Temperature: 0.7\n")
        f.write(f"Samples: 16\n")
        f.write(f"Dataset: AMC2023\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"\nResults:\n")
        f.write(f"  Total Questions: {len(data)}\n")
        f.write(f"  Valid Predictions: {total_valid}\n")
        f.write(f"  Correct: {correct}\n")
        f.write(f"  Accuracy: {100*accuracy:.2f}%\n")
        f.write(f"  Total Time: {total_time:.1f}s\n")
        f.write(f"  Avg Time/Problem: {total_time/len(data):.1f}s\n")
        f.write(f"\nToken Usage:\n")
        f.write(f"  Total Tokens: {token_summary.get('total_tokens', 0)}\n")
        f.write(f"  Prompt Tokens: {token_summary.get('prompt_tokens', 0)}\n")
        f.write(f"  Completion Tokens: {token_summary.get('completion_tokens', 0)}\n")
        f.write(f"  Total Requests: {token_summary.get('requests', 0)}\n")
        f.write(f"  Failed Requests: {token_summary.get('failed_requests', 0)}\n")
        f.write(f"  Avg Tokens/Problem: {token_summary.get('avg_tokens_per_problem', 0):.0f}\n")
        f.write("=" * 70 + "\n")

    # 输出结果
    print("\n" + "=" * 80)
    print(f"{experiment_name} 实验完成！")
    print("=" * 80)
    print(f"总题数: {len(data)}")
    print(f"有效预测: {total_valid}")
    print(f"正确数: {correct}")
    print(f"准确率: {100*accuracy:.2f}%")
    print(f"总耗时: {total_time:.1f}秒")
    print(f"\nToken使用统计:")
    print(f"  总Token数: {token_summary.get('total_tokens', 0)}")
    print(f"  输入Token: {token_summary.get('prompt_tokens', 0)}")
    print(f"  输出Token: {token_summary.get('completion_tokens', 0)}")
    print(f"  请求次数: {token_summary.get('requests', 0)}")
    print(f"  平均Token/题: {token_summary.get('avg_tokens_per_problem', 0):.0f}")
    print("=" * 80)
    print(f"结果已保存到: {results_file}")
    print("=" * 80)

    return accuracy, token_summary

def main():
    """主函数"""
    print("=" * 80)
    print("Best-of-N@16 和 Self-Consistency@maj16 实验")
    print("=" * 80)
    print("将串行执行两个实验，每个实验同时处理6个题目")
    print("=" * 80)

    # 创建模型
    print("\n正在初始化模型...")
    model = create_model()
    print("✓ 模型初始化完成")

    # 加载数据
    print("\n正在加载数据...")
    data = load_amc23_data()
    print(f"✓ 加载完成，共 {len(data)} 道题目")

    # 实验1: Best-of-N@16
    bon_output_dir = os.path.join(project_root, "newoutputs", "best_of_n", "amc23", "qwen30b_bon16")
    bon_acc, bon_tokens = run_experiment(
        "Best-of-N@16",
        process_best_of_n,
        data,
        model,
        bon_output_dir
    )

    # 实验2: Self-Consistency@maj16
    sc_output_dir = os.path.join(project_root, "newoutputs", "self_consistency", "amc23", "qwen30b_maj16")
    sc_acc, sc_tokens = run_experiment(
        "Self-Consistency@maj16",
        process_self_consistency,
        data,
        model,
        sc_output_dir
    )

    # 总结
    print("\n" + "=" * 80)
    print("所有实验完成！")
    print("=" * 80)
    print(f"\nBest-of-N@16:")
    print(f"  准确率: {100*bon_acc:.2f}%")
    print(f"  总Token: {bon_tokens.get('total_tokens', 0)}")
    print(f"\nSelf-Consistency@maj16:")
    print(f"  准确率: {100*sc_acc:.2f}%")
    print(f"  总Token: {sc_tokens.get('total_tokens', 0)}")
    print("=" * 80)

if __name__ == "__main__":
    main()
