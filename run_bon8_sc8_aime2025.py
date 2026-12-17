#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Best-of-N@8 和 Self-Consistency@maj8 实验 - AIME2025

配置:
- Best-of-N@8: 生成8个候选，验证后选最佳
- Self-Consistency@maj8: 生成8条推理路径，多数投票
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

def load_aime2025_data():
    """加载AIME2025数据"""
    data_file = os.path.join(project_root, "data", "AIME2025", "aime2025_combined.jsonl")
    problems = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                problems.append(json.loads(line))
    return problems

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
    """处理单个题目 - Best-of-N"""
    # 为AIME2025生成ID（如果没有id字段）
    question_id = item.get('id', problem_idx + 1)
    question = item['question']
    ground_truth_str = item['answer']

    # 将答案字符串转为数字
    try:
        clean_answer = ground_truth_str.replace('°', '').replace('^\\circ', '').strip()
        ground_truth = int(clean_answer)
    except:
        try:
            ground_truth = float(ground_truth_str)
        except:
            ground_truth = None

    safe_print(f"\n[BoN {problem_idx+1}/{total_problems}] 开始处理题目 ID: {question_id}")

    start_time = time.time()

    try:
        result = best_of_n_forward(
            query=question,
            img_path="",
            model=model,
            n=8,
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
        safe_print(f"[BoN {problem_idx+1}/{total_problems}] ID {question_id}: {status} | "
                  f"预测={predicted}, 真实={ground_truth} | "
                  f"最佳分数={result.get('best_score', 0):.2f} | 耗时={elapsed:.1f}s")

        return {
            'id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'ground_truth_str': ground_truth_str,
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
            'n_verifier_default_scores': result.get('n_verifier_default_scores'),
            'verification_usage': result.get('verification_usage'),
            'candidate_usage': result.get('candidate_usage'),
            'timing': result.get('timing'),
            'n_valid_candidates': result.get('n_valid_candidates'),
            'n_tied_best': result.get('n_tied_best'),
            'selected_is_majority': result.get('selected_is_majority'),
            'answer_counts': result.get('answer_counts', {}),
        }

    except Exception as e:
        safe_print(f"[BoN {problem_idx+1}/{total_problems}] ID {question_id}: 错误 - {str(e)}")
        return {
            'id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'ground_truth_str': ground_truth_str,
            'predicted': None,
            'correct': False,
            'error': str(e)
        }

def process_self_consistency(item, model, problem_idx, total_problems):
    """处理单个题目 - Self-Consistency"""
    question_id = item.get('id', problem_idx + 1)
    question = item['question']
    ground_truth_str = item['answer']

    # 将答案字符串转为数字
    try:
        clean_answer = ground_truth_str.replace('°', '').replace('^\\circ', '').strip()
        ground_truth = int(clean_answer)
    except:
        try:
            ground_truth = float(ground_truth_str)
        except:
            ground_truth = None

    safe_print(f"\n[SC {problem_idx+1}/{total_problems}] 开始处理题目 ID: {question_id}")

    start_time = time.time()

    try:
        result = self_consistency_forward(
            query=question,
            img_path="",
            model=model,
            n=8,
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
        safe_print(f"[SC {problem_idx+1}/{total_problems}] ID {question_id}: {status} | "
                  f"预测={predicted}, 真实={ground_truth} | "
                  f"一致性={result.get('consistency_rate', 0):.0%} | 耗时={elapsed:.1f}s")

        return {
            'id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'ground_truth_str': ground_truth_str,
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
            'candidate_correct_flags': result.get('candidate_correct_flags'),
        }

    except Exception as e:
        safe_print(f"[SC {problem_idx+1}/{total_problems}] ID {question_id}: 错误 - {str(e)}")
        return {
            'id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'ground_truth_str': ground_truth_str,
            'predicted': None,
            'correct': False,
            'error': str(e)
        }

def run_experiment(experiment_name, process_func, data, model, output_dir):
    """运行单个实验"""
    print("\n" + "=" * 80)
    print(f"{experiment_name} 实验 - AIME2025")
    print("=" * 80)
    print(f"配置:")
    print(f"  - 模型: Qwen30B")
    print(f"  - 温度: 0.7")
    print(f"  - 样本数: 8")
    print(f"  - 题目并行度: 6")
    print(f"  - 数据集: AIME2025 (30题)")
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

            # 每5题保存一次中间结果
            if completed % 5 == 0:
                checkpoint_file = os.path.join(output_dir, f"checkpoint_{completed}.json")
                with open(checkpoint_file, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)

    # 按ID排序
    results.sort(key=lambda x: x['id'])

    # 计算总体统计
    total_time = time.time() - start_time
    accuracy = correct / total_valid if total_valid > 0 else 0

    # 汇总token使用情况
    token_summary = aggregate_usage(results)
    diagnostics = aggregate_diagnostics(results)

    # 计算平均一致性率（仅对SC）
    avg_consistency = None
    if 'Self-Consistency' in experiment_name:
        consistency_rates = [r.get('consistency_rate', 0) for r in results if 'consistency_rate' in r]
        if consistency_rates:
            avg_consistency = sum(consistency_rates) / len(consistency_rates)

    # 保存结果
    results_file = os.path.join(output_dir, "results.json")
    output_data = {
        'experiment': experiment_name,
        'model': 'qwen30b',
        'dataset': 'AIME2025',
        'n_samples': 8,
        'temperature': 0.7,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_problems': len(data),
        'correct': correct,
        'accuracy': accuracy,
        'total_time_seconds': total_time,
        'avg_time_per_problem': total_time / len(data) if data else 0,
        'token_usage_summary': token_summary,
        'diagnostics': diagnostics,
        'results': results
    }

    if avg_consistency is not None:
        output_data['avg_consistency_rate'] = avg_consistency

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    # 保存摘要
    summary_file = os.path.join(output_dir, "summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"{experiment_name} - AIME2025\n")
        f.write("=" * 80 + "\n")
        f.write(f"模型: Qwen30B\n")
        f.write(f"数据集: AIME2025\n")
        f.write(f"样本数: 8\n")
        f.write(f"温度: 0.7\n")
        f.write(f"时间戳: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总题数: {len(data)}\n")
        f.write(f"正确数: {correct}\n")
        f.write(f"准确率: {100*accuracy:.2f}%\n")
        f.write(f"总耗时: {total_time:.1f}秒\n")
        f.write(f"平均每题: {total_time/len(data):.1f}秒\n")
        if avg_consistency is not None:
            f.write(f"平均一致性: {100*avg_consistency:.1f}%\n")
        f.write("\nToken使用统计:\n")
        f.write(f"  - 总Tokens: {token_summary.get('total_tokens', 0):,}\n")
        f.write(f"  - Prompt Tokens: {token_summary.get('prompt_tokens', 0):,}\n")
        f.write(f"  - Completion Tokens: {token_summary.get('completion_tokens', 0):,}\n")
        f.write(f"  - 总请求数: {token_summary.get('requests', 0)}\n")
        f.write(f"  - 平均每题Tokens: {token_summary.get('avg_tokens_per_problem', 0):,.0f}\n")
        f.write("=" * 80 + "\n")

    print("\n" + "=" * 80)
    print(f"{experiment_name} 实验完成！")
    print("=" * 80)
    print(f"总题数: {len(data)}")
    print(f"正确数: {correct}")
    print(f"准确率: {100*accuracy:.2f}%")
    print(f"总耗时: {total_time:.1f}秒")
    print(f"平均每题: {total_time/len(data):.1f}秒")
    if avg_consistency is not None:
        print(f"平均一致性: {100*avg_consistency:.1f}%")
    print(f"\nToken使用: {token_summary.get('total_tokens', 0):,} tokens")
    print(f"  - Prompt: {token_summary.get('prompt_tokens', 0):,}")
    print(f"  - Completion: {token_summary.get('completion_tokens', 0):,}")
    print(f"  - 平均每题: {token_summary.get('avg_tokens_per_problem', 0):,.0f}")
    print("=" * 80)
    print(f"结果已保存到: {results_file}")
    print("=" * 80)

    return accuracy, results

def main():
    """主函数"""
    print("=" * 80)
    print("Best-of-N@8 和 Self-Consistency@maj8 实验 - AIME2025")
    print("=" * 80)
    print("配置:")
    print("  - 模型: Qwen30B")
    print("  - 数据集: AIME2025 (30道题)")
    print("  - 样本数: 8")
    print("  - 温度: 0.7")
    print("  - 题目并行度: 6")
    print("  - 执行方式: 串行执行两个实验")
    print("=" * 80)

    # 加载数据
    print("\n正在加载数据...")
    data = load_aime2025_data()
    print(f"✓ 加载完成，共 {len(data)} 道题目")

    # 创建模型
    print("\n正在初始化模型...")
    model = create_model()
    print("✓ 模型初始化完成")

    # 准备输出目录
    bon_output_dir = os.path.join(project_root, "newoutputs", "best_of_n", "aime2025", "qwen30b_bon8")
    sc_output_dir = os.path.join(project_root, "newoutputs", "self_consistency", "aime2025", "qwen30b_maj8")

    # 实验1: Best-of-N@8
    print("\n" + "=" * 80)
    print("开始实验 1/2: Best-of-N@8")
    print("=" * 80)
    bon_accuracy, bon_results = run_experiment(
        "Best-of-N@8",
        process_best_of_n,
        data,
        model,
        bon_output_dir
    )

    # 实验2: Self-Consistency@maj8
    print("\n" + "=" * 80)
    print("开始实验 2/2: Self-Consistency@maj8")
    print("=" * 80)
    sc_accuracy, sc_results = run_experiment(
        "Self-Consistency@maj8",
        process_self_consistency,
        data,
        model,
        sc_output_dir
    )

    # 总结
    print("\n" + "=" * 80)
    print("所有实验完成！")
    print("=" * 80)
    print(f"Best-of-N@8 准确率: {100*bon_accuracy:.2f}%")
    print(f"Self-Consistency@maj8 准确率: {100*sc_accuracy:.2f}%")
    print("=" * 80)
    print(f"Best-of-N@8 结果: {bon_output_dir}")
    print(f"Self-Consistency@maj8 结果: {sc_output_dir}")
    print("=" * 80)

if __name__ == "__main__":
    main()
