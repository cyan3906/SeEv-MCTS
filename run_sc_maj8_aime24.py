#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Self-Consistency@maj8 实验 - AIME24

配置:
- 方法: Self-Consistency@maj8 (生成8条推理路径，多数投票)
- 模型: Qwen30B
- 数据集: AIME24 (30题)
- 并发数: 6个题目同时处理（批次并发）
- Temperature: 0.7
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
from prompt_methods.self_consistency import self_consistency_forward
from prompt_methods.usage_utils import aggregate_usage, aggregate_diagnostics

# 线程安全的打印
print_lock = threading.Lock()

def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs)

def load_aime24_data():
    """加载 AIME24 数据集"""
    data_file = os.path.join(project_root, "data", "AIME24_25", "aime24.jsonl")
    problems = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                problems.append(json.loads(line))
    return problems

def create_model():
    """创建模型"""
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
    numbers = re.findall(r'\d+', answer_str)
    if numbers:
        return int(numbers[-1])
    return None

def process_single_problem(problem_data, model, n_samples, temperature, problem_idx, total_problems):
    """处理单个问题（线程安全）"""
    problem_id = problem_data['id']
    problem = problem_data['problem']
    expected_answer_str = problem_data['answer']

    # 将答案字符串转为整数
    try:
        expected_answer = int(expected_answer_str)
    except:
        expected_answer = None

    safe_print(f"[{problem_idx+1}/{total_problems}] 开始处理题目 ID: {problem_id}")

    start_time = time.time()

    try:
        result = self_consistency_forward(
            query=problem,
            img_path="",
            model=model,
            n=n_samples,
            temperature=temperature,
            gold=str(expected_answer),  # 仅用于事后统计 pass@N
        )

        elapsed = time.time() - start_time
        predicted_answer = extract_answer_number(result.get('response', ''))
        is_correct = (predicted_answer == expected_answer)

        safe_print(f"[{problem_idx+1}/{total_problems}] ID {problem_id}: "
                   f"{'✓ 正确' if is_correct else '✗ 错误'} | "
                   f"预测={predicted_answer}, 真实={expected_answer} | "
                   f"一致性={result.get('consistency_rate', 0):.0%} | "
                   f"耗时={elapsed:.1f}s")

        return {
            'id': problem_id,
            'problem': problem,
            'expected_answer': expected_answer,
            'expected_answer_str': expected_answer_str,
            'predicted_answer': predicted_answer,
            'is_correct': is_correct,
            'time_seconds': elapsed,
            'consistency_rate': result.get('consistency_rate', 0),
            'vote_counts': result.get('vote_counts', {}),
            'token_usage': result.get('token_usage'),
            'pass_at_n': result.get('pass_at_n'),
            'selected_correct': result.get('selected_correct'),
            'n_correct_candidates': result.get('n_correct_candidates'),
            'candidate_correct_flags': result.get('candidate_correct_flags'),
            'failure_reasons': result.get('failure_reasons', {}),
            'candidate_usage': result.get('candidate_usage', result.get('path_usage')),
            'n_truncated_paths': result.get('n_truncated_paths'),
            'gold_votes': result.get('gold_votes'),
            'timing': result.get('timing'),
            'n_valid_paths': result.get('n_valid_paths'),
            'n_tied_top': result.get('n_tied_top'),
            'vote_margin': result.get('vote_margin'),
            'winning_votes': result.get('winning_votes', 0),
            'total_paths': result.get('total_paths', n_samples),
            'response': result.get('response', ''),
        }

    except Exception as e:
        elapsed = time.time() - start_time
        safe_print(f"[{problem_idx+1}/{total_problems}] ID {problem_id}: 错误 - {str(e)}")
        return {
            'id': problem_id,
            'problem': problem,
            'expected_answer': expected_answer,
            'expected_answer_str': expected_answer_str,
            'predicted_answer': None,
            'is_correct': False,
            'time_seconds': elapsed,
            'error': str(e)
        }

def main():
    """主函数"""
    print("=" * 80)
    print("Self-Consistency@maj8 实验 - AIME24")
    print("=" * 80)
    print("配置:")
    print("  - 模型: Qwen30B")
    print("  - 方法: Self-Consistency@maj8 (生成8条推理路径，多数投票)")
    print("  - 并行度: 6个题目同时处理（批次并发）")
    print("  - Temperature: 0.7")
    print("  - 数据集: AIME24 (30道题)")
    print("=" * 80)

    # 加载数据
    print("\n正在加载数据...")
    problems = load_aime24_data()
    print(f"✓ 加载完成，共 {len(problems)} 道题目")

    # 创建模型
    print("\n正在初始化模型...")
    model = create_model()
    print("✓ 模型初始化完成")

    # 准备输出目录（遵循项目规范：newoutputs/self_consistency/{dataset}/{model}_maj{n}/）
    output_dir = os.path.join(project_root, "newoutputs", "self_consistency", "aime24", "qwen30b_maj8")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n输出目录: {output_dir}")

    # 批次并行处理
    print("\n开始处理题目...")
    print("=" * 80)

    all_results = []
    batch_size = 6
    total_batches = (len(problems) + batch_size - 1) // batch_size

    start_time_total = time.time()

    for batch_idx in range(total_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(problems))
        batch_problems = problems[batch_start:batch_end]

        print(f"\n{'='*80}")
        print(f"批次 {batch_idx+1}/{total_batches} - 题目 {batch_start+1} 到 {batch_end}")
        print(f"{'='*80}")

        batch_start_time = time.time()

        # 并行处理这一批的6个问题
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = {}
            for local_idx, problem_data in enumerate(batch_problems):
                global_idx = batch_start + local_idx
                future = executor.submit(
                    process_single_problem,
                    problem_data,
                    model,
                    8,  # n_samples = 8
                    0.7,  # temperature = 0.7
                    global_idx,
                    len(problems)
                )
                futures[future] = global_idx

            # 收集结果
            batch_results = [None] * len(batch_problems)
            for future in as_completed(futures):
                global_idx = futures[future]
                local_idx = global_idx - batch_start
                try:
                    result = future.result()
                    batch_results[local_idx] = result
                except Exception as e:
                    safe_print(f"[ERROR] 题目 {global_idx+1} 失败: {e}")
                    batch_results[local_idx] = {
                        'id': batch_problems[local_idx]['id'],
                        'is_correct': False,
                        'error': str(e)
                    }

        all_results.extend(batch_results)

        batch_elapsed = time.time() - batch_start_time
        correct_in_batch = sum(1 for r in batch_results if r.get('is_correct', False))
        safe_print(f"\n[批次 {batch_idx+1}] 完成，耗时 {batch_elapsed:.1f}s - "
                   f"正确: {correct_in_batch}/{len(batch_problems)}")

        # 显示当前总进度
        completed = len(all_results)
        correct_total = sum(1 for r in all_results if r.get('is_correct', False))
        safe_print(f"--- 总进度: {completed}/{len(problems)} | "
                   f"准确率: {correct_total}/{completed} = {correct_total/completed*100:.2f}% ---")

        # 每批保存一次中间结果
        checkpoint_file = os.path.join(output_dir, f"checkpoint_batch{batch_idx+1}.json")
        with open(checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

    total_time = time.time() - start_time_total

    # 计算统计数据
    correct_count = sum(1 for r in all_results if r.get('is_correct', False))
    accuracy = correct_count / len(problems) if problems else 0

    # 汇总token使用
    token_summary = aggregate_usage(all_results)
    diagnostic_summary = aggregate_diagnostics(all_results)

    # 计算平均一致性率
    consistency_rates = [r.get('consistency_rate', 0) for r in all_results if 'consistency_rate' in r]
    avg_consistency = sum(consistency_rates) / len(consistency_rates) if consistency_rates else 0

    # 保存最终结果
    results_file = os.path.join(output_dir, "results.json")
    output_data = {
        'experiment': 'Self-Consistency@maj8',
        'model': 'qwen30b',
        'dataset': 'AIME24',
        'n_samples': 8,
        'temperature': 0.7,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_problems': len(problems),
        'correct': correct_count,
        'accuracy': accuracy,
        'avg_consistency_rate': avg_consistency,
        'total_time_seconds': total_time,
        'avg_time_per_problem': total_time / len(problems) if problems else 0,
        'token_usage_summary': token_summary,
        'diagnostics': diagnostic_summary,
        'results': all_results
    }

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    # 保存摘要
    summary_file = os.path.join(output_dir, "summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Self-Consistency@maj8 Experiment on AIME24\n")
        f.write("=" * 70 + "\n")
        f.write(f"Model: Qwen30B\n")
        f.write(f"Dataset: AIME24\n")
        f.write(f"N (sampling paths): 8\n")
        f.write(f"Temperature: 0.7\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Problems: {len(problems)}\n")
        f.write(f"Correct: {correct_count}\n")
        f.write(f"Accuracy: {100*accuracy:.2f}%\n")
        f.write(f"Avg Consistency Rate: {100*avg_consistency:.2f}%\n")
        f.write(f"Total Time: {total_time:.1f}s\n")
        f.write(f"Avg Time/Problem: {total_time/len(problems):.1f}s\n")
        f.write("\n" + "=" * 70 + "\n")
        f.write("Token Usage Summary\n")
        f.write("=" * 70 + "\n")
        f.write(f"Total Tokens: {token_summary.get('total_tokens', 0):,}\n")
        f.write(f"Prompt Tokens: {token_summary.get('prompt_tokens', 0):,}\n")
        f.write(f"Completion Tokens: {token_summary.get('completion_tokens', 0):,}\n")
        f.write(f"Total Requests: {token_summary.get('requests', 0)}\n")
        f.write(f"Failed Requests: {token_summary.get('failed_requests', 0)}\n")
        f.write(f"Avg Tokens/Problem: {token_summary.get('avg_tokens_per_problem', 0):.1f}\n")
        f.write("=" * 70 + "\n")

    # 输出最终统计
    print("\n" + "=" * 80)
    print("实验完成！")
    print("=" * 80)
    print(f"总题数: {len(problems)}")
    print(f"正确数: {correct_count}")
    print(f"准确率: {100*accuracy:.2f}%")
    print(f"平均一致性率: {100*avg_consistency:.2f}%")
    print(f"总耗时: {total_time:.1f}秒")
    print(f"平均每题: {total_time/len(problems):.1f}秒")
    print("\n--- Token使用统计 ---")
    print(f"总Token数: {token_summary.get('total_tokens', 0):,}")
    print(f"  - Prompt: {token_summary.get('prompt_tokens', 0):,}")
    print(f"  - Completion: {token_summary.get('completion_tokens', 0):,}")
    print(f"平均每题Token数: {token_summary.get('avg_tokens_per_problem', 0):.1f}")
    print(f"总请求数: {token_summary.get('requests', 0)}")
    print("=" * 80)
    print(f"\n结果已保存到: {results_file}")
    print("=" * 80)

if __name__ == "__main__":
    main()
