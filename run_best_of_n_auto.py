#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
自动运行 Best-of-N 方法在 AIME2026 数据集上的完整实验（无需用户交互）

实验配置:
- Best-of-N@8: 生成8个候选，验证后选最佳
- Best-of-N@16: 生成16个候选，验证后选最佳
- 并发数: 6
- 数据集: AIME2026 (30题)
- 模型: Qwen30B
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
import re

# 设置环境变量避免 OpenBLAS 内存问题
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

# 设置控制台输出编码为 UTF-8
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 添加项目路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 导入模型和方法
from mllms.base_models import Model
from prompt_methods.best_of_n import best_of_n_forward
from prompt_methods.usage_utils import aggregate_usage, aggregate_diagnostics

def load_aime2026_data():
    """加载 AIME2026 完整数据集"""
    data_file = os.path.join(project_root, "data", "AIME2026", "aime2026.jsonl")

    problems = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                problems.append(json.loads(line))

    return problems

def extract_answer_number(answer_text):
    """从答案文本中提取数字"""
    if not answer_text:
        return None

    answer_str = str(answer_text).strip()

    # 尝试直接转换为数字
    try:
        num = float(answer_str)
        return int(num) if num == int(num) else num
    except:
        pass

    # 尝试从文本中提取数字
    numbers = re.findall(r'\d+', answer_str)
    if numbers:
        return int(numbers[-1])  # 取最后一个数字

    return None

def create_model_config():
    """创建模型配置"""
    # 读取环境变量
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

    # 直接使用 Qwen30B_Model，不需要完整的 cfg
    from mllms.qwen30b_model import Qwen30B_Model

    class SimpleLLMConfig:
        def __init__(self):
            self.name = 'qwen30b'
            self.temperature = 0.8
            self.max_output_len = 4096
            self.top_p = 1.0
            self.max_concurrency = 6
            self.max_workers = 6
            self.timeout = 90
            self.retries = 10
            self.max_rps = 0
            self.rate_limit_retries = 8

    return Qwen30B_Model(SimpleLLMConfig())

def run_experiment(n_samples, output_name):
    """运行一个实验配置"""

    print(f"\n{'='*80}")
    print(f"Best-of-N@{n_samples} Experiment on AIME2026")
    print(f"{'='*80}\n")

    print(f"Configuration:")
    print(f"  Method: Best-of-N@{n_samples}")
    print(f"  Model: Qwen30B")
    print(f"  Concurrency: 6")
    print(f"  Temperature: 0.8 (generation), 0.3 (verification)")
    print(f"  Dataset: AIME2026 (30 problems)")
    print(f"  Output: newoutputs/{output_name}/")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 加载数据
    print("Loading AIME2026 data...")
    problems = load_aime2026_data()
    print(f"Loaded {len(problems)} problems\n")

    # 创建模型
    print("Initializing model...")
    model = create_model_config()
    print("Model initialized\n")

    # 创建输出目录
    output_dir = os.path.join(project_root, "newoutputs", output_name)
    os.makedirs(output_dir, exist_ok=True)

    # 运行实验
    results = []
    correct_count = 0
    total_time = 0

    start_time_total = time.time()

    for idx, problem_data in enumerate(problems):
        problem_id = problem_data['id']
        problem = problem_data['problem']
        expected_answer = problem_data['answer']

        print(f"\n{'='*80}")
        print(f"Problem {idx+1}/30 (ID: {problem_id})")
        print(f"{'='*80}")
        print(f"\nProblem: {problem[:150]}..." if len(problem) > 150 else f"\nProblem: {problem}")
        print(f"Expected Answer: {expected_answer}")
        print()

        problem_start_time = time.time()

        try:
            # 调用 Best-of-N
            result = best_of_n_forward(
                query=problem,
                img_path="",  # AIME 问题没有图片
                model=model,
                n=n_samples,
                temperature=0.8,
                max_workers=6,  # 并发数为6
                gold=str(expected_answer),  # 仅用于事后统计 pass@N，不参与选择
            )

            problem_elapsed = time.time() - problem_start_time
            total_time += problem_elapsed

            # 提取答案
            predicted_answer = extract_answer_number(result.get('response', ''))
            is_correct = (predicted_answer == expected_answer)

            if is_correct:
                correct_count += 1

            print(f"\n✓ Completed in {problem_elapsed:.2f}s")
            print(f"Predicted Answer: {predicted_answer}")
            print(f"Correct: {'✓ YES' if is_correct else '✗ NO'}")
            print(f"Best Score: {result.get('best_score', 0):.3f}")
            print(f"All Scores: {[f'{s:.3f}' for s in result.get('all_scores', [])]}")
            print(f"Progress: {correct_count}/{idx+1} correct ({correct_count/(idx+1)*100:.1f}%)")

            results.append({
                'id': problem_id,
                'problem': problem,
                'expected_answer': expected_answer,
                'predicted_answer': predicted_answer,
                'is_correct': is_correct,
                'time_seconds': problem_elapsed,
                'best_score': result.get('best_score', 0),
                'all_scores': result.get('all_scores', []),
                'best_index': result.get('best_index', 0),
                'token_usage': result.get('token_usage'),
                'pass_at_n': result.get('pass_at_n'),
                'selected_correct': result.get('selected_correct'),
                'n_correct_candidates': result.get('n_correct_candidates'),
                'candidate_correct_flags': result.get('candidate_correct_flags'),
                'failure_reasons': result.get('failure_reasons', {}),
                'candidate_usage': result.get('candidate_usage', result.get('path_usage')),
                'n_truncated_candidates': result.get('n_truncated_candidates'),
                'n_verifier_default_scores': result.get('n_verifier_default_scores'),
                'verification_usage': result.get('verification_usage'),
                'timing': result.get('timing'),
                'n_valid_candidates': result.get('n_valid_candidates'),
                'n_tied_best': result.get('n_tied_best'),
                'selected_is_majority': result.get('selected_is_majority'),
                'answer_counts': result.get('answer_counts', {}),
                'reasoning': result.get('reasoning', ''),
                'response': result.get('response', ''),
            })

        except Exception as e:
            problem_elapsed = time.time() - problem_start_time
            total_time += problem_elapsed

            print(f"\n✗ Error after {problem_elapsed:.2f}s: {str(e)}")
            import traceback
            traceback.print_exc()

            results.append({
                'id': problem_id,
                'problem': problem,
                'expected_answer': expected_answer,
                'predicted_answer': None,
                'is_correct': False,
                'time_seconds': problem_elapsed,
                'error': str(e)
            })

        # 每5题保存一次中间结果
        if (idx + 1) % 5 == 0:
            intermediate_file = os.path.join(output_dir, f"results_checkpoint_{idx+1}.json")
            with open(intermediate_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\n[Checkpoint] Saved intermediate results to {intermediate_file}")

    total_elapsed = time.time() - start_time_total

    # 保存完整结果
    results_file = os.path.join(output_dir, "results.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 创建统计摘要
    summary = {
        "method": f"best_of_n_{n_samples}",
        "model": "xop3qwen30b",
        "dataset": "aime2026",
        "concurrency": 6,
        "total_problems": len(problems),
        "correct": correct_count,
        "accuracy": correct_count / len(problems),
        "token_usage": aggregate_usage(results),
        "diagnostics": aggregate_diagnostics(results),
        "total_time_seconds": total_elapsed,
        "avg_time_per_problem": total_time / len(problems),
        "avg_best_score": sum(r.get('best_score', 0) for r in results) / len(results),
        "timestamp": datetime.now().isoformat(),
        "config": {
            "n_samples": n_samples,
            "temperature_generation": 0.8,
            "temperature_verification": 0.3,
            "max_workers": 6
        }
    }

    summary_file = os.path.join(output_dir, "summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 打印最终统计
    print(f"\n{'='*80}")
    print(f"Experiment Complete: Best-of-N@{n_samples}")
    print(f"{'='*80}\n")

    print(f"Results:")
    print(f"  Correct: {correct_count}/30 ({correct_count/30*100:.1f}%)")
    print(f"  Average Score: {summary['avg_best_score']:.3f}")
    print(f"  Total Time: {total_elapsed:.2f}s ({total_elapsed/60:.1f} min)")
    print(f"  Avg Time/Problem: {total_time/30:.2f}s")
    print()
    print(f"Results saved to:")
    print(f"  {results_file}")
    print(f"  {summary_file}")
    print()

    return summary

def main():
    print("\n" + "="*80)
    print("Best-of-N Experiments on AIME2026 - AUTO RUN")
    print("="*80 + "\n")

    print("Running two experiments:")
    print("  1. Best-of-N@8  (8 candidates, 6 concurrent)")
    print("  2. Best-of-N@16 (16 candidates, 6 concurrent)")
    print()

    # 实验 1: Best-of-N@8
    print("Starting Experiment 1: Best-of-N@8")
    summary_8 = run_experiment(
        n_samples=8,
        output_name="aime2026_best_of_n_8_qwen30b_concurrent6"
    )

    print("\n" + "="*80)
    print("Experiment 1 Complete. Starting Experiment 2...")
    print("="*80 + "\n")

    time.sleep(2)  # 短暂休息

    # 实验 2: Best-of-N@16
    print("Starting Experiment 2: Best-of-N@16")
    summary_16 = run_experiment(
        n_samples=16,
        output_name="aime2026_best_of_n_16_qwen30b_concurrent6"
    )

    # 打印对比总结
    print("\n" + "="*80)
    print("All Experiments Complete - Comparison")
    print("="*80 + "\n")

    print(f"Best-of-N@8:")
    print(f"  Accuracy: {summary_8['accuracy']*100:.1f}%")
    print(f"  Avg Score: {summary_8['avg_best_score']:.3f}")
    print(f"  Avg Time: {summary_8['avg_time_per_problem']:.1f}s/problem")
    print()
    print(f"Best-of-N@16:")
    print(f"  Accuracy: {summary_16['accuracy']*100:.1f}%")
    print(f"  Avg Score: {summary_16['avg_best_score']:.3f}")
    print(f"  Avg Time: {summary_16['avg_time_per_problem']:.1f}s/problem")
    print()

    if summary_16['accuracy'] > summary_8['accuracy']:
        improvement = (summary_16['accuracy'] - summary_8['accuracy']) * 100
        print(f"✓ Best-of-N@16 improved accuracy by {improvement:.1f} percentage points")

    print("\n" + "="*80)
    print("All experiments completed successfully!")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == "__main__":
    main()
