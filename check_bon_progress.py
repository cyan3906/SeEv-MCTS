#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速查看 Best-of-N 实验进度
"""

import os
import sys
import json
from datetime import datetime

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

def check_progress():
    """检查实验进度"""

    print("="*80)
    print("Best-of-N Experiments Progress Check")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    print()

    experiments = [
        ("Best-of-N@8", "newoutputs/aime2026_best_of_n_8_qwen30b_concurrent6"),
        ("Best-of-N@16", "newoutputs/aime2026_best_of_n_16_qwen30b_concurrent6")
    ]

    for exp_name, output_dir in experiments:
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
                checkpoints.append((i, checkpoint_file))

        # 检查最终结果
        summary_file = os.path.join(output_dir, "summary.json")

        if os.path.exists(summary_file):
            with open(summary_file, 'r', encoding='utf-8') as f:
                summary = json.load(f)
            print(f"  Status: ✓ COMPLETE")
            print(f"  Accuracy: {summary['accuracy']*100:.1f}% ({summary['correct']}/30)")
            print(f"  Avg Score: {summary.get('avg_best_score', 0):.3f}")
            print(f"  Total Time: {summary['total_time_seconds']/60:.1f} min")
        elif checkpoints:
            latest_num, latest_file = checkpoints[-1]
            with open(latest_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
            correct = sum(1 for r in results if r.get('is_correct', False))
            print(f"  Status: ⏳ IN PROGRESS")
            print(f"  Progress: {latest_num}/30 problems ({latest_num/30*100:.0f}%)")
            print(f"  Correct so far: {correct}/{latest_num} ({correct/latest_num*100:.1f}%)")
        else:
            print(f"  Status: ⏳ Starting...")

        print()

    # 检查日志
    log_file = "run_best_of_n_auto.log"
    if os.path.exists(log_file):
        with open(log_file, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()

        # 查找进度信息
        for line in reversed(lines[-50:]):
            if "Problem" in line and "/30" in line:
                print(f"Latest log: {line.strip()}")
                break

    print()
    print("="*80)

if __name__ == "__main__":
    check_progress()
