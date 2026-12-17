#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Self-Consistency on AIME2026 with DeepSeek
串行运行 SC@maj16 和 SC@maj32
题目级并行：4个题目同时处理
单题内串行：每题的 N 条路径按顺序生成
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
import traceback

# 设置环境变量
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

if sys.platform == 'win32':
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mllms.deepseek_model import DeepSeek_Model
from prompt_methods.self_consistency import self_consistency_forward
from prompt_methods.usage_utils import aggregate_usage, aggregate_diagnostics
from prompt_methods.answer_utils import answers_match, extract_final_answer, _to_number

# 要运行的 N 值（默认 16 32；例如 `python -I run_sc_deepseek.py 8` 只跑 maj8）
N_VALUES = [int(a) for a in sys.argv[1:]] or [16, 32]

# 线程安全的打印
print_lock = threading.Lock()

def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs)
        sys.stdout.flush()

def load_problems():
    """加载 AIME2026 数据"""
    data_file = ROOT / "data" / "AIME2026" / "aime2026.jsonl"
    problems = []
    for line in data_file.read_text(encoding='utf-8').splitlines():
        if line.strip():
            problems.append(json.loads(line))
    return problems

def create_model():
    """创建 DeepSeek 模型"""
    class SimpleLLMConfig:
        def __init__(self):
            self.name = 'deepseek'
            self.temperature = 0.7
            self.max_output_len = 4096
            self.top_p = 1.0
            self.max_concurrency = 4  # 4个题目并行，单题串行
            self.max_workers = 4
            self.timeout = 180
            self.retries = 10
            self.max_rps = 0
            self.rate_limit_retries = 8

    return DeepSeek_Model(SimpleLLMConfig())

def predicted_number(answer_text):
    """提取预测答案的数字"""
    num = _to_number(answer_text)
    if num is None:
        num = _to_number(extract_final_answer(str(answer_text)))
    return num

def process_single_problem(problem_data, model, n_samples, temperature, problem_idx, total_problems, counters, lock):
    """处理单个问题（线程安全）"""
    problem_id = problem_data['id']
    problem = problem_data['problem']
    expected_answer = problem_data['answer']

    safe_print(f"[Problem {problem_idx+1}/{total_problems} ID:{problem_id}] Started with {n_samples} paths")

    start_time = time.time()

    try:
        result = self_consistency_forward(
            query=problem,
            img_path="",
            model=model,
            n=n_samples,
            temperature=temperature,
            max_workers=1,  # 单题内串行生成
            gold=str(expected_answer),
        )

        elapsed = time.time() - start_time
        predicted_answer = predicted_number(result.get('response', ''))
        is_correct = bool(answers_match(result.get('response', ''), expected_answer))

        with lock:
            counters['done'] += 1
            counters['correct'] += int(is_correct)

        tok = (result.get('token_usage') or {}).get('total_tokens')
        safe_print(f"[Problem {problem_idx+1}/{total_problems} ID:{problem_id}] "
                   f"{'✓ CORRECT' if is_correct else '✗ WRONG'} in {elapsed:.1f}s | "
                   f"pred={predicted_answer} gold={expected_answer} | "
                   f"consistency={result.get('consistency_rate', 0):.0%} | "
                   f"tokens={tok:,} | "
                   f"[{counters['done']}/{total_problems} done, {counters['correct']} correct]")

        return {
            'id': problem_id,
            'problem': problem,
            'expected_answer': expected_answer,
            'predicted_answer': predicted_answer,
            'is_correct': is_correct,
            'time_seconds': elapsed,
            'consistency_rate': result.get('consistency_rate', 0),
            'vote_counts': result.get('vote_counts', {}),
            'response': result.get('response'),
            'reasoning': result.get('reasoning'),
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
            'n_unique_answers': result.get('n_unique_answers'),
            'valid_consistency_rate': result.get('valid_consistency_rate'),
            'all_answers': result.get('all_answers'),
        }

    except Exception as e:
        elapsed = time.time() - start_time
        with lock:
            counters['done'] += 1
        safe_print(f"[Problem {problem_idx+1}/{total_problems} ID:{problem_id}] ERROR after {elapsed:.1f}s: {e}")
        traceback.print_exc()
        return {
            'id': problem_id,
            'problem': problem,
            'expected_answer': expected_answer,
            'predicted_answer': None,
            'is_correct': False,
            'time_seconds': elapsed,
            'error': str(e)
        }

def run_experiment(n_samples, problems, model):
    """运行一个 SC 配置"""
    parallel_problems = 4

    print("=" * 80)
    print(f"Self-Consistency@maj{n_samples} on AIME2026 with DeepSeek")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Method: SC@maj{n_samples}")
    print(f"  Model: DeepSeek ({model.model_id})")
    print(f"  Temperature: 0.7")
    print(f"  Sampling paths per problem: {n_samples}")
    print(f"  Problem parallelism: {parallel_problems}")
    print(f"  Path parallelism (per problem): 1 (serial)")
    print(f"  Dataset: AIME2026 (30 problems)")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # 输出目录
    output_dir = ROOT / "newoutputs" / "self_consistency" / "aime2026" / f"deepseek_maj{n_samples}"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = output_dir / "results.jsonl"

    # Resume 逻辑
    done_rows = {}
    if results_jsonl.exists():
        for line in results_jsonl.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get('error'):
                    done_rows[str(r['id'])] = r
        with results_jsonl.open('w', encoding='utf-8') as f:
            for r in done_rows.values():
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

    todo = [p for p in problems if str(p['id']) not in done_rows]

    # 保存配置
    config = {
        "method": "self_consistency",
        "n_samples": n_samples,
        "dataset": "aime2026",
        "data_file": str(ROOT / "data" / "AIME2026" / "aime2026.jsonl"),
        "model": "deepseek",
        "model_id": model.model_id,
        "n_problems": len(problems),
        "parallel_problems": parallel_problems,
        "paths_per_problem": n_samples,
        "path_parallelism": 1,
        "temperature": 0.7,
        "top_p": 1.0,
        "max_output_len": 4096,
        "timeout": 180,
        "retries": 10,
        "started": datetime.now().isoformat(),
        "resumed_problems": len(done_rows),
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f"Output directory: {output_dir}")
    print(f"To run: {len(todo)} problems ({len(done_rows)} already done)\n")
    print("=" * 80 + "\n")

    if not todo:
        print("All problems already completed!")
        # 仍然生成 summary
        all_results = list(done_rows.values())
        all_results.sort(key=lambda r: int(r['id']))
    else:
        # 执行实验
        lock = threading.Lock()
        counters = {'done': len(done_rows), 'correct': sum(int(r['is_correct']) for r in done_rows.values())}
        t0 = time.time()

        all_results = list(done_rows.values())

        with ThreadPoolExecutor(max_workers=parallel_problems) as pool:
            futures = {}
            for idx, prob in enumerate(todo):
                global_idx = problems.index(prob)
                future = pool.submit(
                    process_single_problem,
                    prob, model, n_samples, 0.7,
                    global_idx, len(problems), counters, lock
                )
                futures[future] = prob['id']

            for future in as_completed(futures):
                prob_id = futures[future]
                try:
                    result = future.result()
                    all_results.append(result)
                    with lock:
                        with results_jsonl.open('a', encoding='utf-8') as f:
                            f.write(json.dumps(result, ensure_ascii=False) + '\n')
                except Exception as e:
                    safe_print(f"[ERROR] Problem {prob_id} failed: {e}")

        wall = time.time() - t0

        # 排序并保存
        all_results.sort(key=lambda r: int(r['id']))
        (output_dir / "results.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding='utf-8')

    # 生成摘要
    correct_count = sum(1 for r in all_results if r.get('is_correct', False))
    avg_consistency = sum(r.get('consistency_rate', 0) for r in all_results) / len(all_results) if all_results else 0

    summary = {
        "method": f"self_consistency_maj{n_samples}",
        "model": "deepseek",
        "model_id": model.model_id,
        "dataset": "aime2026",
        "temperature": 0.7,
        "n_samples": n_samples,
        "problem_parallelism": parallel_problems,
        "path_parallelism": 1,
        "total_problems": len(problems),
        "correct": correct_count,
        "accuracy": correct_count / len(problems) if problems else 0,
        "token_usage": aggregate_usage(all_results),
        "diagnostics": aggregate_diagnostics(all_results),
        "avg_consistency_rate": avg_consistency,
        "wall_seconds_this_invocation": wall if todo else 0,
        "sum_problem_seconds": sum(r.get('time_seconds', 0) for r in all_results),
        "avg_time_per_problem": sum(r.get('time_seconds', 0) for r in all_results) / len(all_results) if all_results else 0,
        "timestamp": datetime.now().isoformat(),
        "config": config,
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    # 打印摘要
    print("\n" + "=" * 80)
    print(f"SC@maj{n_samples} Complete")
    print("=" * 80)
    print(f"\nAccuracy: {correct_count}/{len(problems)} ({summary['accuracy']:.1%})")
    print(f"Avg Consistency: {avg_consistency:.1%}")
    print(f"Pass@{n_samples}: {summary['diagnostics'].get('pass_at_n', 'N/A')}")
    print(f"Total tokens: {summary['token_usage']['total_tokens']:,}")
    if todo:
        print(f"Wall time: {wall / 60:.1f} min")
    print(f"Avg time per problem: {summary['avg_time_per_problem']:.1f}s")
    print(f"\nResults saved to: {output_dir}")
    print("=" * 80 + "\n")

    return summary

def main():
    print("=" * 80)
    print("Self-Consistency Experiments on AIME2026 with DeepSeek")
    print("=" * 80)
    print("\nConfiguration:")
    print("  - " + ", ".join(f"SC@maj{n}" for n in N_VALUES))
    print("  - Model: DeepSeek")
    print("  - Temperature: 0.7")
    print("  - Problem parallelism: 4")
    print("  - Path parallelism: 1 (serial per problem)")
    print("  - Execution: Serial (" + "→".join(str(n) for n in N_VALUES) + ")")
    print()

    # 加载数据
    print("Loading AIME2026 data...")
    problems = load_problems()
    print(f"Loaded {len(problems)} problems\n")

    # 创建模型
    print("Initializing DeepSeek model...")
    model = create_model()
    print(f"Model initialized: {model.model_id}\n")

    # 按顺序串行执行各个 N
    summaries = [run_experiment(n, problems, model) for n in N_VALUES]

    # 最终对比
    print("\n" + "=" * 80)
    print("All Experiments Complete - Comparison")
    print("=" * 80 + "\n")

    for s in summaries:
        print(f"SC@maj{s['n_samples']} (DeepSeek):")
        print(f"  Accuracy: {s['accuracy']*100:.1f}% ({s['correct']}/30)")
        print(f"  Avg Consistency: {s['avg_consistency_rate']:.1%}")
        print(f"  Pass@N: {s['diagnostics']['pass_at_n']:.1%}")
        print(f"  Total tokens: {s['token_usage']['total_tokens']:,}")
        print()

    print("=" * 80)
    print("Experiments completed successfully!")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

if __name__ == "__main__":
    main()
