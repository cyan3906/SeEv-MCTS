#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Self-Consistency@maj32 on AIME2026 with Qwen30B
题目级并行：6个题目同时处理
路径级并行：每题内部6条路径同时生成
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
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mllms.qwen30b_model import Qwen30B_Model
from prompt_methods.self_consistency import self_consistency_forward
from prompt_methods.usage_utils import aggregate_usage, aggregate_diagnostics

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
    """创建 Qwen30B 模型"""
    class SimpleLLMConfig:
        def __init__(self):
            self.name = 'qwen30b'
            self.temperature = 0.7
            self.max_output_len = 4096
            self.top_p = 1.0
            self.max_concurrency = 12  # 6题 × 每题内2个并发
            self.max_workers = 12
            self.timeout = 90
            self.retries = 10
            self.max_rps = 0
            self.rate_limit_retries = 8

    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding='utf-8').splitlines():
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

def process_single_problem(problem_data, model, n_samples, temperature, problem_idx, total_problems, counters, lock):
    """处理单个问题（线程安全）"""
    problem_id = problem_data['id']
    problem = problem_data['problem']
    expected_answer = problem_data['answer']

    safe_print(f"[Problem {problem_idx+1}/{total_problems} ID:{problem_id}] Started")

    start_time = time.time()

    try:
        result = self_consistency_forward(
            query=problem,
            img_path="",
            model=model,
            n=n_samples,
            temperature=temperature,
            max_workers=6,  # 每题内部6条路径并发
            gold=str(expected_answer),
        )

        elapsed = time.time() - start_time
        predicted_answer = extract_answer_number(result.get('response', ''))
        is_correct = (predicted_answer == expected_answer)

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
        }

    except Exception as e:
        elapsed = time.time() - start_time
        with lock:
            counters['done'] += 1
        safe_print(f"[Problem {problem_idx+1}/{total_problems} ID:{problem_id}] ERROR after {elapsed:.1f}s: {e}")
        import traceback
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

def main():
    n_samples = 32
    parallel_problems = 6

    print("=" * 80)
    print("Self-Consistency@maj32 on AIME2026")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Method: SC@maj{n_samples}")
    print(f"  Model: Qwen30B")
    print(f"  Temperature: 0.7")
    print(f"  Sampling paths per problem: {n_samples}")
    print(f"  Problem parallelism: {parallel_problems}")
    print(f"  Path parallelism (per problem): 6")
    print(f"  Dataset: AIME2026 (30 problems)")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # 加载数据
    print("Loading AIME2026 data...")
    problems = load_problems()
    print(f"Loaded {len(problems)} problems\n")

    # 创建模型
    print("Initializing Qwen30B model...")
    model = create_model()
    print(f"Model initialized: {model.model_id}\n")

    # 输出目录
    output_dir = ROOT / "newoutputs" / "self_consistency" / "aime2026" / "qwen30b_maj32"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = output_dir / "results.jsonl"

    # Resume 逻辑：检查已完成的题目
    done_rows = {}
    if results_jsonl.exists():
        for line in results_jsonl.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get('error'):
                    done_rows[str(r['id'])] = r
        # 重写文件，去掉错误的行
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
        "model": "qwen30b",
        "model_id": model.model_id,
        "n_problems": len(problems),
        "parallel_problems": parallel_problems,
        "paths_per_problem": n_samples,
        "path_parallelism": 6,
        "temperature": 0.7,
        "top_p": 1.0,
        "max_output_len": 4096,
        "timeout": 90,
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
        return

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
                # 实时保存到 jsonl
                with lock:
                    with results_jsonl.open('a', encoding='utf-8') as f:
                        f.write(json.dumps(result, ensure_ascii=False) + '\n')
            except Exception as e:
                safe_print(f"[ERROR] Problem {prob_id} failed: {e}")

    wall = time.time() - t0

    # 排序并保存最终结果
    all_results.sort(key=lambda r: int(r['id']))
    (output_dir / "results.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding='utf-8')

    # 生成摘要
    correct_count = sum(1 for r in all_results if r.get('is_correct', False))
    avg_consistency = sum(r.get('consistency_rate', 0) for r in all_results) / len(all_results)

    summary = {
        "method": f"self_consistency_maj{n_samples}",
        "model": "qwen30b",
        "model_id": model.model_id,
        "dataset": "aime2026",
        "temperature": 0.7,
        "n_samples": n_samples,
        "problem_parallelism": parallel_problems,
        "path_parallelism": 6,
        "total_problems": len(problems),
        "correct": correct_count,
        "accuracy": correct_count / len(problems),
        "token_usage": aggregate_usage(all_results),
        "diagnostics": aggregate_diagnostics(all_results),
        "avg_consistency_rate": avg_consistency,
        "wall_seconds_this_invocation": wall,
        "sum_problem_seconds": sum(r['time_seconds'] for r in all_results),
        "avg_time_per_problem": sum(r['time_seconds'] for r in all_results) / len(all_results),
        "timestamp": datetime.now().isoformat(),
        "config": config,
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    # 打印最终摘要
    print("\n" + "=" * 80)
    print(f"SC@maj{n_samples} Complete")
    print("=" * 80)
    print(f"\nAccuracy: {correct_count}/{len(problems)} ({summary['accuracy']:.1%})")
    print(f"Avg Consistency: {avg_consistency:.1%}")
    print(f"Pass@{n_samples}: {summary['diagnostics'].get('pass_at_n', 'N/A')}")
    print(f"Total tokens: {summary['token_usage']['total_tokens']:,}")
    print(f"Wall time: {wall / 60:.1f} min")
    print(f"Avg time per problem: {summary['avg_time_per_problem']:.1f}s")
    print(f"\nResults saved to: {output_dir}")
    print("=" * 80)

if __name__ == "__main__":
    main()

