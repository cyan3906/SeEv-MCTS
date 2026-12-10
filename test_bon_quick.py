#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速测试 Best-of-N@8 修复是否有效（仅测试前3题）
"""

import os
import sys
import json
import time
from datetime import datetime
import re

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

def load_test_problems(num_problems=None):
    """加载测试问题"""
    data_file = os.path.join(project_root, "data", "AIME2026", "aime2026.jsonl")

    problems = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if num_problems and idx >= num_problems:
                break
            if line.strip():
                problems.append(json.loads(line))

    return problems

def create_model():
    """创建模型"""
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

    return Qwen30B_Model(SimpleLLMConfig())

def extract_answer_number(answer_text):
    """从答案文本中提取数字"""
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

def main():
    import sys

    # 从命令行参数获取配置
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    num_problems = int(sys.argv[2]) if len(sys.argv) > 2 else 30

    print("="*80)
    print(f"Best-of-N@{n_samples} Experiment ({num_problems} problems)")
    print("="*80)
    print()

    # 加载测试数据
    print("Loading problems...")
    problems = load_test_problems(num_problems)
    print(f"Loaded {len(problems)} problems\n")

    # 创建模型
    print("Initializing model...")
    model = create_model()
    print("Model initialized\n")

    # 运行每道题
    results = []
    start_time_total = time.time()

    for idx, problem_data in enumerate(problems):
        problem_id = problem_data['id']
        problem = problem_data['problem']
        expected_answer = problem_data['answer']

        print(f"{'='*80}")
        print(f"Problem {idx+1}/{len(problems)} (ID: {problem_id})")
        print(f"{'='*80}")
        print(f"\nProblem: {problem[:150]}...")
        print(f"Expected: {expected_answer}\n")

        start_time = time.time()

        try:
            result = best_of_n_forward(
                query=problem,
                img_path="",
                model=model,
                n=n_samples,
                temperature=0.8,
                max_workers=6
            )

            elapsed = time.time() - start_time

            predicted_answer = extract_answer_number(result.get('response', ''))
            is_correct = (predicted_answer == expected_answer)

            print(f"\n✓ Completed in {elapsed:.2f}s")
            print(f"Predicted: {predicted_answer}")
            print(f"Correct: {'✓ YES' if is_correct else '✗ NO'}")
            print(f"Best Score: {result.get('best_score', 0):.3f}")
            print(f"All Scores: {[f'{s:.3f}' for s in result.get('all_scores', [])]}")

            results.append({
                'id': problem_id,
                'problem': problem,
                'expected_answer': expected_answer,
                'predicted_answer': predicted_answer,
                'is_correct': is_correct,
                'time_seconds': elapsed,
                'best_score': result.get('best_score', 0),
                'all_scores': result.get('all_scores', []),
            })

        except Exception as e:
            print(f"\n✗ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            results.append({
                'id': problem_id,
                'problem': problem,
                'expected_answer': expected_answer,
                'predicted_answer': None,
                'is_correct': False,
                'time_seconds': elapsed if 'elapsed' in locals() else 0,
                'error': str(e)
            })

        # 每5题保存检查点
        if (idx + 1) % 5 == 0:
            output_dir = f"newoutputs/aime2026_best_of_n_{n_samples}_qwen30b_concurrent6"
            os.makedirs(output_dir, exist_ok=True)
            checkpoint_file = os.path.join(output_dir, f"results_checkpoint_{idx+1}.json")
            with open(checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\n[Checkpoint] Saved to {checkpoint_file}")

    total_time_elapsed = time.time() - start_time_total

    # 保存最终结果
    output_dir = f"newoutputs/aime2026_best_of_n_{n_samples}_qwen30b_concurrent6"
    os.makedirs(output_dir, exist_ok=True)

    results_file = os.path.join(output_dir, "results.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 总结
    print(f"\n{'='*80}")
    print("Experiment Summary")
    print(f"{'='*80}\n")

    correct = sum(1 for r in results if r.get('is_correct', False))
    avg_score = sum(r.get('best_score', 0) for r in results) / len(results)
    total_time = sum(r.get('time_seconds', 0) for r in results)

    summary = {
        "method": f"best_of_n_{n_samples}",
        "model": "xop3qwen30b",
        "dataset": "aime2026",
        "concurrency": 6,
        "total_problems": len(problems),
        "correct": correct,
        "accuracy": correct / len(problems),
        "total_time_seconds": total_time_elapsed,
        "avg_time_per_problem": total_time / len(problems),
        "avg_best_score": avg_score,
        "timestamp": datetime.now().isoformat(),
    }

    summary_file = os.path.join(output_dir, "summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Accuracy: {correct}/{len(problems)} ({correct/len(problems)*100:.1f}%)")
    print(f"Avg Score: {avg_score:.3f}")
    print(f"Total Time: {total_time_elapsed/60:.1f} min")
    print(f"\nResults saved to: {output_dir}")
    print()

    return 0

if __name__ == "__main__":
    exit(main())
