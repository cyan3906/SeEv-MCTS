#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Self-Consistency 实验 - 题目级并行

配置:
- SC@maj8, SC@maj16, SC@maj32
- 温度: 0.7
- 题目并行度: 6
- 串行执行三个配置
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

def load_aime2026_data():
    """加载 AIME2026 数据"""
    data_file = os.path.join(project_root, "data", "AIME2026", "aime2026.jsonl")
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
    expected_answer = problem_data['answer']

    safe_print(f"[Thread] Problem {problem_idx+1}/{total_problems} (ID: {problem_id}) started")

    start_time = time.time()

    try:
        result = self_consistency_forward(
            query=problem,
            img_path="",
            model=model,
            n=n_samples,
            temperature=temperature,
            gold=str(expected_answer),  # 仅用于事后统计 pass@N，不参与选择
        )

        elapsed = time.time() - start_time
        predicted_answer = extract_answer_number(result.get('response', ''))
        is_correct = (predicted_answer == expected_answer)

        safe_print(f"[Thread] Problem {problem_idx+1}/{total_problems} completed in {elapsed:.1f}s - "
                   f"{'✓ CORRECT' if is_correct else '✗ WRONG'} "
                   f"(pred={predicted_answer}, exp={expected_answer}, "
                   f"consistency={result.get('consistency_rate', 0):.0%})")

        return {
            'id': problem_id,
            'problem': problem,
            'expected_answer': expected_answer,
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
        }

    except Exception as e:
        elapsed = time.time() - start_time
        safe_print(f"[Thread] Problem {problem_idx+1}/{total_problems} ERROR after {elapsed:.1f}s: {str(e)}")
        return {
            'id': problem_id,
            'problem': problem,
            'expected_answer': expected_answer,
            'predicted_answer': None,
            'is_correct': False,
            'time_seconds': elapsed,
            'error': str(e)
        }

def run_sc_experiment(n_samples, output_name, problems, model):
    """运行一个 Self-Consistency 配置"""

    safe_print(f"\n{'='*80}")
    safe_print(f"Self-Consistency@maj{n_samples} Experiment")
    safe_print(f"{'='*80}\n")

    safe_print(f"Configuration:")
    safe_print(f"  Method: SC@maj{n_samples}")
    safe_print(f"  Model: Qwen30B")
    safe_print(f"  Temperature: 0.7")
    safe_print(f"  Sampling paths: {n_samples}")
    safe_print(f"  Problem parallelism: 6")
    safe_print(f"  Dataset: AIME2026 (30 problems)")
    safe_print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    output_dir = os.path.join(project_root, "newoutputs", output_name)
    os.makedirs(output_dir, exist_ok=True)

    start_time_total = time.time()
    all_results = []

    # 分批处理，每批6个题目并行
    batch_size = 6
    total_batches = (len(problems) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(problems))
        batch_problems = problems[batch_start:batch_end]

        safe_print(f"\n{'='*80}")
        safe_print(f"Batch {batch_idx+1}/{total_batches} - Problems {batch_start+1} to {batch_end}")
        safe_print(f"{'='*80}\n")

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
                    n_samples,
                    0.7,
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
                    safe_print(f"[ERROR] Problem {global_idx+1} failed: {e}")
                    batch_results[local_idx] = {
                        'id': batch_problems[local_idx]['id'],
                        'is_correct': False,
                        'error': str(e)
                    }

        all_results.extend(batch_results)

        batch_elapsed = time.time() - batch_start_time
        correct_in_batch = sum(1 for r in batch_results if r.get('is_correct', False))
        safe_print(f"\n[Batch {batch_idx+1}] Completed in {batch_elapsed:.1f}s - "
                   f"Correct: {correct_in_batch}/{len(batch_problems)}")

        # 保存检查点
        if batch_end % 5 == 0 or batch_end == len(problems):
            checkpoint_file = os.path.join(output_dir, f"results_checkpoint_{batch_end}.json")
            with open(checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            safe_print(f"[Checkpoint] Saved to {checkpoint_file}")

    total_elapsed = time.time() - start_time_total

    # 保存最终结果
    results_file = os.path.join(output_dir, "results.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # 创建摘要
    correct_count = sum(1 for r in all_results if r.get('is_correct', False))
    avg_consistency = sum(r.get('consistency_rate', 0) for r in all_results) / len(all_results)

    summary = {
        "method": f"self_consistency_maj{n_samples}",
        "model": "xop3qwen30b",
        "dataset": "aime2026",
        "temperature": 0.7,
        "n_samples": n_samples,
        "problem_parallelism": 6,
        "total_problems": len(problems),
        "correct": correct_count,
        "accuracy": correct_count / len(problems),
        "token_usage": aggregate_usage(all_results),
        "diagnostics": aggregate_diagnostics(all_results),
        "avg_consistency_rate": avg_consistency,
        "total_time_seconds": total_elapsed,
        "avg_time_per_problem": total_elapsed / len(problems),
        "timestamp": datetime.now().isoformat()
    }

    summary_file = os.path.join(output_dir, "summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 打印摘要
    safe_print(f"\n{'='*80}")
    safe_print(f"SC@maj{n_samples} Complete")
    safe_print(f"{'='*80}\n")
    safe_print(f"Accuracy: {correct_count}/30 ({correct_count/30*100:.1f}%)")
    safe_print(f"Avg Consistency: {avg_consistency:.1%}")
    safe_print(f"Total Time: {total_elapsed/60:.1f} min")
    safe_print(f"Results: {output_dir}\n")

    return summary

def main():
    print("="*80)
    print("Self-Consistency Experiments on AIME2026")
    print("="*80)
    print("\nConfiguration:")
    print("  - SC@maj8, SC@maj16, SC@maj32")
    print("  - Temperature: 0.7")
    print("  - Problem parallelism: 6")
    print("  - Execution: Serial (8→16→32)")
    print()

    # 加载数据
    print("Loading AIME2026 data...")
    problems = load_aime2026_data()
    print(f"Loaded {len(problems)} problems\n")

    # 创建模型
    print("Initializing model...")
    model = create_model()
    print("Model initialized\n")

    # 串行执行三个实验
    summaries = []

    # 实验1: SC@maj8
    summary_8 = run_sc_experiment(
        n_samples=8,
        output_name="aime2026_sc_maj8_qwen30b_concurrent6",
        problems=problems,
        model=model
    )
    summaries.append(summary_8)

    # 实验2: SC@maj16
    summary_16 = run_sc_experiment(
        n_samples=16,
        output_name="aime2026_sc_maj16_qwen30b_concurrent6",
        problems=problems,
        model=model
    )
    summaries.append(summary_16)

    # 实验3: SC@maj32
    summary_32 = run_sc_experiment(
        n_samples=32,
        output_name="aime2026_sc_maj32_qwen30b_concurrent6",
        problems=problems,
        model=model
    )
    summaries.append(summary_32)

    # 最终对比
    print("\n" + "="*80)
    print("All Experiments Complete - Comparison")
    print("="*80 + "\n")

    for s in summaries:
        print(f"SC@maj{s['n_samples']}:")
        print(f"  Accuracy: {s['accuracy']*100:.1f}% ({s['correct']}/30)")
        print(f"  Avg Consistency: {s['avg_consistency_rate']:.1%}")
        print(f"  Time: {s['total_time_seconds']/60:.1f} min")
        print()

    print("="*80)
    print("Experiments completed successfully!")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == "__main__":
    main()
