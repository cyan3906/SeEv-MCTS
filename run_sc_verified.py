#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
运行 Self-Consistency 实验 - 基于已验证的架构

用法:
  python run_sc_verified.py 8    # SC@maj8
  python run_sc_verified.py 16   # SC@maj16
  python run_sc_verified.py 32   # SC@maj32
"""

import os
import sys
import json
import time
from datetime import datetime
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

print("Step 1: Imports...")
from mllms.qwen30b_model import Qwen30B_Model
from prompt_methods.self_consistency import self_consistency_forward
from prompt_methods.usage_utils import aggregate_usage, aggregate_diagnostics
print("Step 2: Imports successful")

def load_problems():
    data_file = os.path.join(project_root, "data", "AIME2026", "aime2026.jsonl")
    problems = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                problems.append(json.loads(line))
    return problems

def create_model():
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
                    key, value = key.strip(), value.strip()
                    if key == "QWEN30B_API_KEY":
                        os.environ["OPENAI_API_KEY"] = value
                    elif key == "QWEN30B_API_URL":
                        base_url = value.replace('/chat/completions', '') if '/chat/completions' in value else value
                        os.environ["OPENAI_API_BASE"] = base_url

    return Qwen30B_Model(SimpleLLMConfig())

def extract_answer_number(answer_text):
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
    print("="*80)
    print("Self-Consistency Experiment (Verified Architecture)")
    print("="*80)

    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print(f"\nSC@maj{n_samples} starting...")

    print("\nLoading problems...")
    problems = load_problems()
    print(f"Loaded {len(problems)} problems")

    print("\nInitializing model...")
    model = create_model()
    print("Model initialized")

    output_dir = f"newoutputs/aime2026_sc_maj{n_samples}_qwen30b_concurrent6"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output: {output_dir}\n")

    start_time_total = time.time()
    all_results = []

    # 分批处理（6个题并行）
    batch_size = 6
    for batch_idx in range(0, len(problems), batch_size):
        batch_problems = problems[batch_idx:batch_idx+batch_size]
        print(f"\n{'='*80}")
        print(f"Batch {batch_idx//batch_size + 1}: Processing problems {batch_idx+1}-{batch_idx+len(batch_problems)}")
        print(f"{'='*80}")

        def process_one(problem_data):
            pid = problem_data['id']
            problem = problem_data['problem']
            expected = problem_data['answer']

            print(f"[{pid}] Starting...")
            t0 = time.time()

            try:
                result = self_consistency_forward(
                    query=problem,
                    img_path="",
                    model=model,
                    n=n_samples,
                    temperature=0.7,
                    max_workers=6,
                    gold=str(expected),  # 仅用于事后统计 pass@N，不参与选择
                )

                elapsed = time.time() - t0
                predicted = extract_answer_number(result.get('response', ''))
                correct = (predicted == expected)

                print(f"[{pid}] {elapsed:.1f}s - {'✓' if correct else '✗'} "
                      f"pred={predicted} exp={expected} "
                      f"consistency={result.get('consistency_rate', 0):.0%}")

                return {
                    'id': pid,
                    'problem': problem,
                    'expected_answer': expected,
                    'predicted_answer': predicted,
                    'is_correct': correct,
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
                }

            except Exception as e:
                elapsed = time.time() - t0
                print(f"[{pid}] ERROR: {e}")
                import traceback
                traceback.print_exc()
                return {
                    'id': pid,
                    'problem': problem,
                    'expected_answer': expected,
                    'is_correct': False,
                    'time_seconds': elapsed,
                    'error': str(e)
                }

        # 并行处理这一批
        with ThreadPoolExecutor(max_workers=batch_size) as executor:
            futures = [executor.submit(process_one, p) for p in batch_problems]
            batch_results = []
            for f in as_completed(futures):
                batch_results.append(f.result())

        all_results.extend(batch_results)

        # 保存检查点
        if len(all_results) % 5 == 0 or len(all_results) == len(problems):
            checkpoint = os.path.join(output_dir, f"results_checkpoint_{len(all_results)}.json")
            with open(checkpoint, 'w', encoding='utf-8') as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            correct_so_far = sum(1 for r in all_results if r.get('is_correct', False))
            print(f"\n[Checkpoint] {len(all_results)}/30 complete, {correct_so_far} correct")

    total_elapsed = time.time() - start_time_total

    # 保存最终结果
    with open(os.path.join(output_dir, "results.json"), 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    correct = sum(1 for r in all_results if r.get('is_correct', False))
    avg_consistency = sum(r.get('consistency_rate', 0) for r in all_results) / len(all_results)

    summary = {
        "method": f"self_consistency_maj{n_samples}",
        "model": "xop3qwen30b",
        "dataset": "aime2026",
        "temperature": 0.7,
        "n_samples": n_samples,
        "problem_parallelism": 6,
        "total_problems": len(problems),
        "correct": correct,
        "accuracy": correct / len(problems),
        "token_usage": aggregate_usage(all_results),
        "diagnostics": aggregate_diagnostics(all_results),
        "avg_consistency_rate": avg_consistency,
        "total_time_seconds": total_elapsed,
        "timestamp": datetime.now().isoformat()
    }

    with open(os.path.join(output_dir, "summary.json"), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*80}")
    print(f"SC@maj{n_samples} COMPLETE")
    print(f"{'='*80}")
    print(f"Accuracy: {correct}/30 ({correct/30*100:.1f}%)")
    print(f"Avg Consistency: {avg_consistency:.1%}")
    print(f"Time: {total_elapsed/60:.1f} min")
    print(f"Results: {output_dir}")
    print("="*80)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
