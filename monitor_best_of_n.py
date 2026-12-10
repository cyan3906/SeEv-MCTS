#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
监控 Best-of-N 实验进度
"""

import os
import sys
import time
import json
from datetime import datetime

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

def monitor_progress():
    """监控实验进度"""

    output_dirs = [
        "newoutputs/aime2026_best_of_n_8_qwen30b_concurrent6",
        "newoutputs/aime2026_best_of_n_16_qwen30b_concurrent6"
    ]

    log_file = "run_best_of_n_auto.log"

    print("="*80)
    print("Best-of-N Experiments Progress Monitor")
    print("="*80)
    print()

    # 检查日志文件
    if os.path.exists(log_file):
        file_size = os.path.getsize(log_file)
        print(f"Log file: {log_file} ({file_size:,} bytes)")

        # 显示最后几行日志
        with open(log_file, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
            print("\nLast 20 lines of log:")
            print("-"*80)
            for line in lines[-20:]:
                print(line.rstrip())
    else:
        print(f"Log file not found: {log_file}")
        print("Experiment may not have started yet...")

    print("\n" + "="*80)
    print("Experiment Progress")
    print("="*80 + "\n")

    # 检查每个实验的进度
    for idx, output_dir in enumerate(output_dirs, 1):
        exp_name = "Best-of-N@8" if idx == 1 else "Best-of-N@16"
        print(f"{exp_name}:")

        if not os.path.exists(output_dir):
            print(f"  Status: Not started yet")
            print()
            continue

        # 检查检查点文件
        checkpoints = []
        for i in [5, 10, 15, 20, 25, 30]:
            checkpoint_file = os.path.join(output_dir, f"results_checkpoint_{i}.json")
            if os.path.exists(checkpoint_file):
                checkpoints.append(i)

        # 检查最终结果
        results_file = os.path.join(output_dir, "results.json")
        summary_file = os.path.join(output_dir, "summary.json")

        if os.path.exists(summary_file):
            with open(summary_file, 'r', encoding='utf-8') as f:
                summary = json.load(f)
            print(f"  Status: ✓ COMPLETE")
            print(f"  Accuracy: {summary['accuracy']*100:.1f}% ({summary['correct']}/30)")
            print(f"  Avg Score: {summary['avg_best_score']:.3f}")
            print(f"  Total Time: {summary['total_time_seconds']/60:.1f} min")
        elif checkpoints:
            latest = checkpoints[-1]
            checkpoint_file = os.path.join(output_dir, f"results_checkpoint_{latest}.json")
            with open(checkpoint_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
            correct = sum(1 for r in results if r.get('is_correct', False))
            print(f"  Status: ⏳ IN PROGRESS")
            print(f"  Progress: {latest}/30 problems ({latest/30*100:.0f}%)")
            print(f"  Correct so far: {correct}/{latest} ({correct/latest*100:.1f}%)")
        else:
            print(f"  Status: ⏳ Starting...")

        print()

    print("="*80)
    print(f"Monitored at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == "__main__":
    while True:
        os.system('cls' if os.name == 'nt' else 'clear')
        monitor_progress()

        print("\nRefreshing in 30 seconds... (Ctrl+C to exit)")
        try:
            time.sleep(30)
        except KeyboardInterrupt:
            print("\n\nMonitoring stopped.")
            break
